//! Multiclass classification by decomposition into binary sub-models.
//!
//! A K-class problem is split into binary problems, either one per pair of
//! classes (one-vs-one) or one per class against all the others (one-vs-all).
//! Each binary problem is learnt by the ordinary binary engine, and the
//! sub-models are then combined by an aggregation rule.

use crate::data::{Data, UNKNOWN_CLASS};
use crate::experiment::Experiment;
use crate::individual::{base_language, Individual, RATIO_LANG, TERNARY_LANG};
use crate::param::FitFunction;
use crate::param::{Param, TaskType};
use log::{info, warn};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// How a K-class problem is split into binary problems.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum MulticlassStrategy {
    /// One sub-model per pair of classes, trained on the samples of that pair.
    ovo,
    /// One sub-model per class, trained against all the other classes pooled.
    ova,
}

/// How the sub-model outputs are combined into one class.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum MulticlassAggregation {
    /// Each sub-model votes for one class; ties go to the most frequent training class.
    vote,
    /// Votes, with ties broken by the summed confidence of the votes received.
    vote_tie_break,
    /// The class with the largest summed signed confidence wins.
    maximization,
}

/// How far the sub-models of a multiclass model must use the same variables.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
#[allow(non_camel_case_types)]
pub enum MulticlassSharing {
    /// Each sub-model keeps the variables its own search selected.
    #[default]
    unconstrained,
    /// The variables selected by at least two sub-models form a core that every
    /// sub-model uses, completed by a few variables of its own.
    semi_constrained,
    /// Every sub-model uses all the variables selected by any sub-model.
    fully_constrained,
}

/// One binary sub-model of a multiclass model.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct SubModel {
    /// Class predicted when the score is at or above the threshold.
    pub positive: usize,
    /// Class predicted otherwise; `None` means "any other class" (one-vs-all).
    pub negative: Option<usize>,
    /// The binary model.
    pub individual: Individual,
    /// Standard deviation of (score - threshold) on the training samples of this
    /// sub-model. Margins are divided by it so sub-models are comparable.
    pub margin_sd: f64,
    /// Feature means of the training view (z-score data type only).
    #[serde(default)]
    pub feature_means: HashMap<usize, f64>,
    /// Feature standard deviations of the training view (z-score data type only).
    #[serde(default)]
    pub feature_stds: HashMap<usize, f64>,
}

impl SubModel {
    /// Standardised signed margin per sample: positive values favour `positive`.
    pub fn margins(&self, data: &Data) -> Vec<f64> {
        let scores = if self.feature_means.is_empty() {
            self.individual.evaluate(data)
        } else {
            let mut view = data.clone();
            view.feature_means = self.feature_means.clone();
            view.feature_stds = self.feature_stds.clone();
            self.individual.evaluate(&view)
        };
        let sd = if self.margin_sd > 0.0 {
            self.margin_sd
        } else {
            1.0
        };
        scores
            .iter()
            .map(|s| (s - self.individual.cls.threshold) / sd)
            .collect()
    }
}

/// Performance of a multiclass model on one dataset.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
pub struct MulticlassMetrics {
    /// Fraction of labelled samples predicted correctly.
    pub accuracy: f64,
    /// Mean of the per-class recalls.
    pub balanced_accuracy: f64,
    /// Mean of the per-class precisions (0 for a class never predicted).
    pub macro_precision: f64,
    /// Mean of the per-class recalls (0 for a class with no sample).
    pub macro_recall: f64,
    /// Mean of the per-class F1 scores.
    pub macro_f1: f64,
    /// Per-class recall, in class order.
    pub recall: Vec<f64>,
    /// Per-class precision, in class order.
    pub precision: Vec<f64>,
    /// `confusion[t][p]` = number of samples of class `t` predicted as class `p`.
    pub confusion: Vec<Vec<usize>>,
    /// Mean AUC of the sub-models, each on the samples of its own binary problem.
    pub mean_submodel_auc: f64,
    /// AUC of each sub-model on the samples of its own binary problem.
    #[serde(default)]
    pub submodel_auc: Vec<f64>,
    /// Accuracy of each sub-model on the samples of its own binary problem.
    #[serde(default)]
    pub submodel_accuracy: Vec<f64>,
    /// Number of labelled samples used.
    pub n: usize,
}

/// Computes multiclass metrics from predicted and true classes.
///
/// Samples whose true label is not in `0..n_classes` (unlabelled) are ignored.
/// `mean_submodel_auc` is left at 0; it needs the sub-model scores.
pub fn compute_metrics(predicted: &[usize], y: &[f64], n_classes: usize) -> MulticlassMetrics {
    let mut confusion = vec![vec![0usize; n_classes]; n_classes];
    for (&p, &t) in predicted.iter().zip(y.iter()) {
        if t >= 0.0 && t.fract() == 0.0 && (t as usize) < n_classes && p < n_classes {
            confusion[t as usize][p] += 1;
        }
    }
    let n: usize = confusion.iter().map(|row| row.iter().sum::<usize>()).sum();
    let correct: usize = (0..n_classes).map(|c| confusion[c][c]).sum();

    let ratio = |num: usize, den: usize| {
        if den > 0 {
            num as f64 / den as f64
        } else {
            0.0
        }
    };
    let mut recall = Vec::with_capacity(n_classes);
    let mut precision = Vec::with_capacity(n_classes);
    let mut f1_sum = 0.0;
    for c in 0..n_classes {
        let support: usize = confusion[c].iter().sum();
        let predicted_c: usize = (0..n_classes).map(|t| confusion[t][c]).sum();
        let r = ratio(confusion[c][c], support);
        let p = ratio(confusion[c][c], predicted_c);
        f1_sum += if r + p > 0.0 {
            2.0 * r * p / (r + p)
        } else {
            0.0
        };
        recall.push(r);
        precision.push(p);
    }
    let mean = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let macro_recall = mean(&recall);
    MulticlassMetrics {
        accuracy: ratio(correct, n),
        balanced_accuracy: macro_recall,
        macro_precision: mean(&precision),
        macro_recall,
        macro_f1: if n_classes > 0 {
            f1_sum / n_classes as f64
        } else {
            0.0
        },
        recall,
        precision,
        confusion,
        mean_submodel_auc: 0.0,
        submodel_auc: Vec::new(),
        submodel_accuracy: Vec::new(),
        n,
    }
}

/// The binary problems of a decomposition, as (positive class, negative class).
///
/// One-vs-one gives every pair `a < b` with `b` positive, mirroring the binary
/// convention that the higher code is the positive class. One-vs-all gives one
/// entry per class with `None` as the negative side.
pub fn class_pairs(n_classes: usize, strategy: MulticlassStrategy) -> Vec<(usize, Option<usize>)> {
    match strategy {
        MulticlassStrategy::ovo => (0..n_classes)
            .flat_map(|a| ((a + 1)..n_classes).map(move |b| (b, Some(a))))
            .collect(),
        MulticlassStrategy::ova => (0..n_classes).map(|c| (c, None)).collect(),
    }
}

/// Builds the binary dataset of one sub-problem from multiclass data.
///
/// Samples of `positive` get y = 1. With `negative = Some(b)` only samples of
/// class `b` are kept, with y = 0; with `None` every other labelled sample is
/// kept with y = 0. Unlabelled samples are dropped. The result is plain binary
/// data (`multiclass = false`) whose `classes` are `[negative name, positive name]`.
pub fn binary_view(data: &Data, positive: usize, negative: Option<usize>) -> Data {
    let keep = |label: f64| -> bool {
        if label == UNKNOWN_CLASS || label < 0.0 {
            return false;
        }
        match negative {
            Some(neg) => label == positive as f64 || label == neg as f64,
            None => true,
        }
    };
    let indices: Vec<usize> = (0..data.sample_len).filter(|&i| keep(data.y[i])).collect();
    let mut view = data.subset(indices);
    for label in view.y.iter_mut() {
        *label = if *label == positive as f64 { 1.0 } else { 0.0 };
    }
    let name = |c: usize| {
        data.classes
            .get(c)
            .cloned()
            .unwrap_or_else(|| c.to_string())
    };
    view.multiclass = false;
    view.classes = vec![
        negative.map(name).unwrap_or_else(|| "rest".to_string()),
        name(positive),
    ];
    view
}

/// Combines standardised margins into one class per sample.
///
/// `margins[s][i]` is the margin of sub-model `s` for sample `i`; `pairs[s]` gives
/// its (positive, negative) classes. Remaining ties go to the class with the
/// larger `priors` value, then to the lower class index, so the result never
/// depends on the other samples or on a random draw.
pub fn aggregate(
    margins: &[Vec<f64>],
    pairs: &[(usize, Option<usize>)],
    n_classes: usize,
    aggregation: MulticlassAggregation,
    priors: &[f64],
) -> Vec<usize> {
    let n_samples = margins.first().map(|m| m.len()).unwrap_or(0);
    let prior = |c: usize| priors.get(c).copied().unwrap_or(0.0);
    // Highest score wins; candidates are scanned in class order so that, at equal
    // score and prior, the lower index is kept.
    let best = |candidates: &[usize], score: &dyn Fn(usize) -> f64| -> usize {
        let mut winner = candidates[0];
        for &c in &candidates[1..] {
            let (sc, sw) = (score(c), score(winner));
            if sc > sw || (sc == sw && prior(c) > prior(winner)) {
                winner = c;
            }
        }
        winner
    };
    let all: Vec<usize> = (0..n_classes).collect();

    (0..n_samples)
        .map(|i| {
            let mut votes = vec![0usize; n_classes];
            // Confidence of the votes each class received.
            let mut support = vec![0.0f64; n_classes];
            // Signed evidence: margins in favour minus margins against.
            let mut signed = vec![0.0f64; n_classes];
            for (s, &(pos, neg)) in pairs.iter().enumerate() {
                let m = margins[s][i];
                signed[pos] += m;
                if let Some(neg) = neg {
                    signed[neg] -= m;
                }
                if m >= 0.0 {
                    votes[pos] += 1;
                    support[pos] += m;
                } else if let Some(neg) = neg {
                    votes[neg] += 1;
                    support[neg] += -m;
                }
            }
            if aggregation == MulticlassAggregation::maximization {
                return best(&all, &|c| signed[c]);
            }
            let max_votes = *votes.iter().max().unwrap_or(&0);
            // One-vs-all with no positive sub-model: no class claimed the sample.
            let candidates: Vec<usize> = if max_votes == 0 {
                all.clone()
            } else {
                (0..n_classes).filter(|&c| votes[c] == max_votes).collect()
            };
            if candidates.len() == 1 {
                return candidates[0];
            }
            match aggregation {
                MulticlassAggregation::vote => best(&candidates, &|_| 0.0),
                _ if max_votes == 0 => best(&candidates, &|c| signed[c]),
                _ => best(&candidates, &|c| support[c]),
            }
        })
        .collect()
}

/// A multiclass model: binary sub-models plus the rule that combines them.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct MulticlassModel {
    /// Decomposition used.
    pub strategy: MulticlassStrategy,
    /// Aggregation rule used at prediction time.
    pub aggregation: MulticlassAggregation,
    /// Class names, in code order.
    pub classes: Vec<String>,
    /// Class frequencies in the training data, used to settle remaining ties.
    pub class_priors: Vec<f64>,
    /// Variable-sharing regime the sub-models were built under.
    #[serde(default)]
    pub sharing: MulticlassSharing,
    /// Variables every sub-model was made to use (empty when unconstrained), sorted.
    #[serde(default)]
    pub core_features: Vec<usize>,
    /// The binary sub-models.
    pub submodels: Vec<SubModel>,
}

impl MulticlassModel {
    /// Number of classes.
    pub fn n_classes(&self) -> usize {
        self.classes.len()
    }

    /// Number of distinct features used across all sub-models.
    pub fn k(&self) -> usize {
        self.features().len()
    }

    /// Distinct feature indices used across all sub-models, sorted.
    pub fn features(&self) -> Vec<usize> {
        let mut features: Vec<usize> = self
            .submodels
            .iter()
            .flat_map(|s| s.individual.features.keys().copied())
            .collect();
        features.sort_unstable();
        features.dedup();
        features
    }

    /// Features used by at least two sub-models, sorted.
    pub fn shared_features(&self) -> Vec<usize> {
        let mut counts: HashMap<usize, usize> = HashMap::new();
        for s in &self.submodels {
            for f in s.individual.features.keys() {
                *counts.entry(*f).or_insert(0) += 1;
            }
        }
        let mut shared: Vec<usize> = counts
            .into_iter()
            .filter(|(_, n)| *n >= 2)
            .map(|(f, _)| f)
            .collect();
        shared.sort_unstable();
        shared
    }

    fn pairs(&self) -> Vec<(usize, Option<usize>)> {
        self.submodels
            .iter()
            .map(|s| (s.positive, s.negative))
            .collect()
    }

    /// Predicted class code for every sample of `data`.
    pub fn predict(&self, data: &Data) -> Vec<usize> {
        let margins: Vec<Vec<f64>> = self.submodels.iter().map(|s| s.margins(data)).collect();
        self.aggregate_margins(&margins)
    }

    fn aggregate_margins(&self, margins: &[Vec<f64>]) -> Vec<usize> {
        aggregate(
            margins,
            &self.pairs(),
            self.n_classes(),
            self.aggregation,
            &self.class_priors,
        )
    }

    /// Metrics of the model on multiclass `data`.
    ///
    /// Each sub-model is scored once on all samples; its own AUC and accuracy are
    /// then taken over the samples of its binary problem only.
    pub fn evaluate(&self, data: &Data) -> MulticlassMetrics {
        let margins: Vec<Vec<f64>> = self.submodels.iter().map(|s| s.margins(data)).collect();
        let predicted = self.aggregate_margins(&margins);
        let mut metrics = compute_metrics(&predicted, &data.y, self.n_classes());
        for (s, m) in self.submodels.iter().zip(margins.iter()) {
            let (mut values, mut labels) = (Vec::new(), Vec::new());
            for (i, &y) in data.y.iter().enumerate() {
                let label = if y == s.positive as f64 {
                    1.0
                } else if y >= 0.0 && s.negative.map_or(true, |neg| y == neg as f64) {
                    0.0
                } else {
                    continue;
                };
                values.push(m[i]);
                labels.push(label);
            }
            let correct = values
                .iter()
                .zip(labels.iter())
                .filter(|(v, l)| (**v >= 0.0) == (**l == 1.0))
                .count();
            metrics
                .submodel_auc
                .push(crate::utils::compute_auc_from_value(&values, &labels));
            metrics
                .submodel_accuracy
                .push(correct as f64 / values.len().max(1) as f64);
        }
        let aucs: Vec<f64> = metrics
            .submodel_auc
            .iter()
            .copied()
            .filter(|auc| auc.is_finite())
            .collect();
        if !aucs.is_empty() {
            metrics.mean_submodel_auc = aucs.iter().sum::<f64>() / aucs.len() as f64;
        }
        metrics
    }
}

/// Result of a multiclass run.
#[derive(Serialize, Deserialize, Clone)]
pub struct MulticlassExperiment {
    /// Identifier, built like the binary experiment id.
    pub id: String,
    /// Engine version that produced the experiment.
    pub gpredomics_version: String,
    /// Start time of the run.
    pub timestamp: String,
    /// Parameters of the run.
    pub parameters: Param,
    /// Multiclass training data.
    pub train_data: Data,
    /// Multiclass test data, if any.
    pub test_data: Option<Data>,
    /// The binary experiment of each sub-problem, in sub-model order.
    pub sub_experiments: Vec<Experiment>,
    /// The model made of the best sub-model of each binary experiment.
    pub model: MulticlassModel,
    /// Metrics on the training data.
    pub train_metrics: MulticlassMetrics,
    /// Metrics on the test data, if any.
    pub test_metrics: Option<MulticlassMetrics>,
    /// Cross-validation of the whole procedure (`general.cv`), if it was asked for.
    #[serde(default)]
    pub cv: Option<MulticlassCv>,
    /// Wall-clock duration in seconds.
    pub execution_time: f64,
}

/// One fold of a multiclass cross-validation.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct MulticlassFold {
    /// The model learned on the training part of the fold.
    pub model: MulticlassModel,
    /// Metrics on the samples the fold's model was learned from.
    pub train_metrics: MulticlassMetrics,
    /// Metrics on the samples left out of the fold.
    pub valid_metrics: MulticlassMetrics,
}

/// Mean and standard deviation of a metric over the folds.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Default)]
pub struct FoldStat {
    /// Mean over the folds.
    pub mean: f64,
    /// Standard deviation over the folds (population formula).
    pub sd: f64,
}

/// Cross-validation of a multiclass run: the whole procedure (decomposition,
/// sub-model search, aggregation) is repeated on each training part and scored on
/// the samples left out.
#[derive(Serialize, Deserialize, Clone, PartialEq)]
pub struct MulticlassCv {
    /// The folds, in order.
    pub folds: Vec<MulticlassFold>,
    /// Accuracy on the left-out samples.
    pub accuracy: FoldStat,
    /// Balanced accuracy on the left-out samples.
    pub balanced_accuracy: FoldStat,
    /// Macro F1 on the left-out samples.
    pub macro_f1: FoldStat,
    /// Accuracy on the training part of each fold.
    pub train_accuracy: FoldStat,
}

fn fold_stat(values: &[f64]) -> FoldStat {
    if values.is_empty() {
        return FoldStat::default();
    }
    FoldStat {
        mean: values.iter().sum::<f64>() / values.len() as f64,
        sd: std_dev(values),
    }
}

/// Cross-validates the multiclass procedure on `data` with `param.cv.outer_folds`
/// stratified folds.
fn cross_validate(data: &Data, param: &Param, running: Arc<AtomicBool>) -> MulticlassCv {
    let mut rng = ChaCha8Rng::seed_from_u64(param.general.seed);
    let folds = crate::cv::CV::new_from_param(data, param, &mut rng, param.cv.outer_folds);
    let mut fold_param = param.clone();
    fold_param.general.cv = false;

    let n_folds = folds.training_sets.len();
    let mut out = Vec::with_capacity(n_folds);
    for (i, (train, valid)) in folds
        .training_sets
        .into_iter()
        .zip(folds.validation_folds.into_iter())
        .enumerate()
    {
        info!(
            "Multiclass cross-validation fold {}/{}: {} training samples, {} left out",
            i + 1,
            n_folds,
            train.sample_len,
            valid.sample_len
        );
        let exp = run_multiclass_on_data(train, Some(valid), &fold_param, running.clone());
        out.push(MulticlassFold {
            model: exp.model,
            train_metrics: exp.train_metrics,
            valid_metrics: exp.test_metrics.unwrap_or_default(),
        });
    }
    let of = |f: &dyn Fn(&MulticlassFold) -> f64| -> FoldStat {
        fold_stat(&out.iter().map(f).collect::<Vec<f64>>())
    };
    MulticlassCv {
        accuracy: of(&|f| f.valid_metrics.accuracy),
        balanced_accuracy: of(&|f| f.valid_metrics.balanced_accuracy),
        macro_f1: of(&|f| f.valid_metrics.macro_f1),
        train_accuracy: of(&|f| f.train_metrics.accuracy),
        folds: out,
    }
}

/// Standard deviation of a slice (population formula); 0 for fewer than two values.
fn std_dev(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
}

/// A sub-model from a binary model and the training view it was learned on.
fn make_submodel(
    positive: usize,
    negative: Option<usize>,
    individual: Individual,
    view: &Data,
) -> SubModel {
    let scores = individual.evaluate(view);
    let margins: Vec<f64> = scores
        .iter()
        .map(|v| v - individual.cls.threshold)
        .collect();
    SubModel {
        positive,
        negative,
        individual,
        margin_sd: std_dev(&margins),
        feature_means: view.feature_means.clone(),
        feature_stds: view.feature_stds.clone(),
    }
}

/// A model that uses exactly the variables of `support` on a binary view.
///
/// Each variable gets the sign of its association with the positive class in the
/// view (mean in the positive class against mean in the negative class), in the
/// data type of `template`. The model is a ratio if `template` is one, a ternary
/// model otherwise, since a variable forced into a sub-model can be associated
/// with either class. The threshold is the one that optimises `fit` on the view.
fn fixed_support_model(
    template: &Individual,
    support: &BTreeSet<usize>,
    view: &Data,
    fit: &FitFunction,
    k_penalty: f64,
) -> Individual {
    let mut model = Individual::new();
    model.language = if base_language(template.language) == RATIO_LANG {
        RATIO_LANG
    } else {
        TERNARY_LANG
    };
    model.data_type = template.data_type;
    model.epsilon = template.epsilon;
    model.epoch = template.epoch;
    for &feature in support {
        let (mut sums, mut counts) = ([0.0f64; 2], [0usize; 2]);
        for (sample, &y) in view.y.iter().enumerate() {
            if y == 0.0 || y == 1.0 {
                let class = y as usize;
                sums[class] += view.X.get(&(sample, feature)).copied().unwrap_or(0.0);
                counts[class] += 1;
            }
        }
        let mean = |c: usize| {
            if counts[c] > 0 {
                sums[c] / counts[c] as f64
            } else {
                0.0
            }
        };
        model
            .features
            .insert(feature, if mean(1) >= mean(0) { 1 } else { -1 });
    }
    model.count_k();
    model.compute_hash();
    let objective = model.compute_roc_and_metrics(view, fit, None).5;
    model.fit = objective - k_penalty * model.k as f64;
    model
}

/// Largest model size the search of `param` may return, or `fallback` for an
/// algorithm without such a limit.
fn k_budget(param: &Param, fallback: usize) -> usize {
    match param.general.algo.as_str() {
        "ga" => param.ga.k_max,
        "beam" => param.beam.k_stop,
        "aco" => param.aco.k_max,
        "sa" => param.sa.k_max,
        "ils" => param.ils.k_max,
        _ => fallback,
    }
}

/// Rebuilds the sub-models under the variable-sharing regime of `param`.
///
/// `submodels` come from independent searches (the unconstrained regime) and
/// `experiments[s].train_data` is the training view of sub-model `s`. Returns the
/// variables every sub-model now uses, sorted (empty when nothing was changed).
///
/// * `fully_constrained`: every sub-model uses the union of the variables of all
///   sub-models.
/// * `semi_constrained`: the variables found in at least two sub-models form the
///   core. Each sub-model uses the core and then takes back, one at a time, the
///   variable of its own that improves its penalised fit most, while it improves
///   and within the size limit of the search. With an empty core the sub-models
///   are left as they are.
fn apply_sharing(
    submodels: &mut [SubModel],
    experiments: &[Experiment],
    param: &Param,
) -> Vec<usize> {
    let sharing = param.multiclass.sharing;
    if sharing == MulticlassSharing::unconstrained || submodels.len() < 2 {
        return Vec::new();
    }
    let supports: Vec<BTreeSet<usize>> = submodels
        .iter()
        .map(|s| s.individual.features.keys().copied().collect())
        .collect();
    let mut occurrences: HashMap<usize, usize> = HashMap::new();
    for support in &supports {
        for &f in support {
            *occurrences.entry(f).or_insert(0) += 1;
        }
    }
    let min_occurrences = if sharing == MulticlassSharing::fully_constrained {
        1
    } else {
        2
    };
    let core: BTreeSet<usize> = occurrences
        .iter()
        .filter(|(_, &n)| n >= min_occurrences)
        .map(|(&f, _)| f)
        .collect();
    if core.is_empty() {
        warn!("Multiclass sharing: no variable is shared by two sub-models, the sub-models are left unconstrained");
        return Vec::new();
    }
    let largest = supports.iter().map(|s| s.len()).max().unwrap_or(0);
    let budget = k_budget(param, largest).max(largest);
    let fit = &param.general.fit;
    let k_penalty = param.general.k_penalty;

    for (s, submodel) in submodels.iter_mut().enumerate() {
        let view = &experiments[s].train_data;
        let template = submodel.individual.clone();
        let build = |support: &BTreeSet<usize>| {
            fixed_support_model(&template, support, view, fit, k_penalty)
        };
        let mut support = core.clone();
        let mut best = build(&support);
        if sharing == MulticlassSharing::semi_constrained {
            let mut own: Vec<usize> = supports[s].difference(&core).copied().collect();
            while support.len() < budget && !own.is_empty() {
                let mut candidate: Option<(usize, Individual)> = None;
                for (pos, &f) in own.iter().enumerate() {
                    let mut tried = support.clone();
                    tried.insert(f);
                    let model = build(&tried);
                    if candidate.as_ref().map_or(true, |(_, m)| model.fit > m.fit) {
                        candidate = Some((pos, model));
                    }
                }
                match candidate {
                    Some((pos, model)) if model.fit > best.fit => {
                        support.insert(own.remove(pos));
                        best = model;
                    }
                    _ => break,
                }
            }
        }
        *submodel = make_submodel(submodel.positive, submodel.negative, best, view);
    }
    info!(
        "Multiclass sharing {:?}: {} variables used by every sub-model",
        sharing,
        core.len()
    );
    core.into_iter().collect()
}

/// Parameters of the binary run of one sub-problem.
fn sub_param(param: &Param, classes: &[String]) -> Param {
    let mut sub = param.clone();
    sub.general.task = Some(TaskType::binary);
    sub.general.threshold_ci_n_bootstrap = 0;
    sub.general.save_exp = String::new();
    sub.general.csv_report = false;
    sub.data.classes = classes.to_vec();
    sub.data.inverse_classes = false;
    sub.data.holdout_ratio = 0.0;
    sub.voting.vote = false;
    // Cross-validation is done around the whole multiclass procedure, not inside a sub-problem.
    sub.general.cv = false;
    sub
}

/// Loads the multiclass training and test data named in `param`.
fn load(param: &Param) -> Result<(Data, Option<Data>), Box<dyn std::error::Error>> {
    let mut data = Data::new();
    data.load_data_multiclass(
        &param.data.X,
        &param.data.y,
        param.data.features_in_rows,
        &param.data.classes,
    )?;
    if !param.data.feature_annotations.is_empty() {
        match data.load_feature_annotation(&param.data.feature_annotations) {
            Ok(fa) => data.feature_annotations = Some(fa),
            Err(e) => warn!("Could not load feature annotations: {}", e),
        }
    }
    if !param.data.sample_annotations.is_empty() {
        match data.load_sample_annotation(&param.data.sample_annotations) {
            Ok(sa) => data.sample_annotations = Some(sa),
            Err(e) => warn!("Could not load sample annotations: {}", e),
        }
    }
    let test = if !param.data.Xtest.is_empty() && !param.data.ytest.is_empty() {
        let mut td = Data::new();
        td.load_data_multiclass(
            &param.data.Xtest,
            &param.data.ytest,
            param.data.features_in_rows,
            &data.classes,
        )?;
        Some(td)
    } else {
        None
    };
    Ok((data, test))
}

/// Runs a multiclass experiment from the files named in `param`.
///
/// # Panics
///
/// Panics if the data cannot be loaded, like the binary `run`.
pub fn run_multiclass(param: &Param, running: Arc<AtomicBool>) -> MulticlassExperiment {
    let (mut data, mut test_data) = match load(param) {
        Ok(loaded) => loaded,
        Err(e) => panic!("Failed to load data: {}", e),
    };
    if test_data.is_none() && param.data.holdout_ratio > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(param.general.seed);
        let stratify_by = if data.sample_annotations.is_some() {
            Some(param.cv.stratify_by.as_str())
        } else {
            None
        };
        let (train, holdout) =
            data.train_test_split(param.data.holdout_ratio, &mut rng, stratify_by);
        data = train;
        test_data = Some(holdout);
    }
    run_multiclass_on_data(data, test_data, param, running)
}

/// Runs a multiclass experiment on data already in memory.
///
/// `data` (and `test_data`) must be multiclass data, as produced by
/// [`Data::load_data_multiclass`]. One binary experiment is run per sub-problem
/// with the algorithm named in `param`; the best model of each becomes a sub-model.
pub fn run_multiclass_on_data(
    data: Data,
    test_data: Option<Data>,
    param: &Param,
    running: Arc<AtomicBool>,
) -> MulticlassExperiment {
    assert!(
        data.multiclass,
        "run_multiclass_on_data needs multiclass data"
    );
    let start = std::time::Instant::now();
    let timestamp = chrono::Local::now().format("%Y-%m-%d_%H-%M-%S").to_string();
    let cv = if param.general.cv {
        Some(cross_validate(&data, param, running.clone()))
    } else {
        None
    };
    let n_classes = data.n_classes();
    let strategy = param.multiclass.strategy;
    let pairs = class_pairs(n_classes, strategy);

    let labelled = data.y.iter().filter(|&&v| v >= 0.0).count().max(1) as f64;
    let class_priors: Vec<f64> = (0..n_classes)
        .map(|c| data.y.iter().filter(|&&v| v == c as f64).count() as f64 / labelled)
        .collect();

    let mut sub_experiments = Vec::with_capacity(pairs.len());
    let mut submodels = Vec::with_capacity(pairs.len());
    let (mut view_time, mut train_time) = (0.0f64, 0.0f64);
    for (s, &(positive, negative)) in pairs.iter().enumerate() {
        let step = std::time::Instant::now();
        let view = binary_view(&data, positive, negative);
        let view_test = test_data
            .as_ref()
            .map(|td| binary_view(td, positive, negative));
        view_time += step.elapsed().as_secs_f64();
        info!(
            "Multiclass sub-model {}/{}: {} vs {} ({} samples)",
            s + 1,
            pairs.len(),
            view.classes[1],
            view.classes[0],
            view.sample_len
        );
        let sub = sub_param(param, &view.classes);
        let step = std::time::Instant::now();
        let exp = crate::run_on_data(view, view_test, &sub, running.clone());
        train_time += step.elapsed().as_secs_f64();

        let mut individual = exp
            .final_population
            .as_ref()
            .and_then(|pop| pop.individuals.first().cloned())
            .unwrap_or_else(|| {
                panic!(
                    "No model was produced for the sub-problem {} vs {}",
                    exp.train_data.classes[1], exp.train_data.classes[0]
                )
            });
        // Make sure the threshold is the one that optimises the fit on this view.
        individual.compute_roc_and_metrics(&exp.train_data, &sub.general.fit, None);
        submodels.push(make_submodel(
            positive,
            negative,
            individual,
            &exp.train_data,
        ));
        sub_experiments.push(exp);
    }

    let core_features = apply_sharing(&mut submodels, &sub_experiments, param);
    let model = MulticlassModel {
        strategy,
        aggregation: param.multiclass.aggregation,
        classes: data.classes.clone(),
        class_priors,
        sharing: param.multiclass.sharing,
        core_features,
        submodels,
    };
    let step = std::time::Instant::now();
    let train_metrics = model.evaluate(&data);
    let test_metrics = test_data.as_ref().map(|td| model.evaluate(td));
    info!(
        "Multiclass timing: views {:.2}s, sub-model training {:.2}s, aggregation and metrics {:.2}s",
        view_time,
        train_time,
        step.elapsed().as_secs_f64()
    );

    let git_hash = option_env!("GPREDOMICS_GIT_SHA").unwrap_or("unknown");
    MulticlassExperiment {
        id: format!(
            "{}_{}_multiclass_{}",
            param.general.save_exp.split('.').next().unwrap_or(""),
            param.general.algo,
            timestamp
        ),
        gpredomics_version: format!("{}#{}", env!("CARGO_PKG_VERSION"), git_hash),
        timestamp,
        parameters: param.clone(),
        train_data: data,
        test_data,
        sub_experiments,
        model,
        train_metrics,
        test_metrics,
        cv,
        execution_time: start.elapsed().as_secs_f64(),
    }
}

impl MulticlassExperiment {
    /// Human-readable summary: metrics, confusion matrix and the sub-models.
    pub fn display_results(&self) -> String {
        let model = &self.model;
        let mut text = format!(
            "\n=============== Multiclass experiment {} ===============\n\n",
            self.id
        );
        text.push_str(&format!(
            "Classes ({}): {}\nStrategy: {:?}   Aggregation: {:?}   Sub-models: {}\n",
            model.n_classes(),
            model.classes.join(", "),
            model.strategy,
            model.aggregation,
            model.submodels.len()
        ));
        if model.sharing != MulticlassSharing::unconstrained {
            text.push_str(&format!(
                "Sharing: {:?} ({} variables used by every sub-model)\n",
                model.sharing,
                model.core_features.len()
            ));
        }
        text.push_str(&format!(
            "Distinct features: {} ({} shared by at least two sub-models)\n\n",
            model.k(),
            model.shared_features().len()
        ));

        let line = |name: &str, m: &MulticlassMetrics| {
            format!(
                "{:<6} n={:<5} accuracy={:.3}  balanced_accuracy={:.3}  macro_f1={:.3}  macro_precision={:.3}  mean_submodel_auc={:.3}\n",
                name, m.n, m.accuracy, m.balanced_accuracy, m.macro_f1, m.macro_precision, m.mean_submodel_auc
            )
        };
        text.push_str(&line("Train", &self.train_metrics));
        if let Some(test) = &self.test_metrics {
            text.push_str(&line("Test", test));
        }

        if let Some(cv) = &self.cv {
            text.push_str(&format!(
                "\nCross-validation ({} folds; mean ± sd on the left-out samples)\n  accuracy={:.3} ± {:.3}  balanced_accuracy={:.3} ± {:.3}  macro_f1={:.3} ± {:.3}  (training accuracy {:.3} ± {:.3})\n",
                cv.folds.len(),
                cv.accuracy.mean, cv.accuracy.sd,
                cv.balanced_accuracy.mean, cv.balanced_accuracy.sd,
                cv.macro_f1.mean, cv.macro_f1.sd,
                cv.train_accuracy.mean, cv.train_accuracy.sd
            ));
            for (i, fold) in cv.folds.iter().enumerate() {
                text.push_str(&format!(
                    "  fold {}: n={} accuracy={:.3} balanced_accuracy={:.3} macro_f1={:.3} features={}\n",
                    i + 1,
                    fold.valid_metrics.n,
                    fold.valid_metrics.accuracy,
                    fold.valid_metrics.balanced_accuracy,
                    fold.valid_metrics.macro_f1,
                    fold.model.k()
                ));
            }
        }

        let shown = self.test_metrics.as_ref().unwrap_or(&self.train_metrics);
        let which = if self.test_metrics.is_some() {
            "test"
        } else {
            "train"
        };
        let width = model
            .classes
            .iter()
            .map(|c| c.len())
            .max()
            .unwrap_or(5)
            .max(5);
        text.push_str(&format!(
            "\nConfusion matrix ({}; rows = true class, columns = predicted)\n",
            which
        ));
        text.push_str(&format!("{:>w$} ", "", w = width));
        for c in &model.classes {
            text.push_str(&format!("{:>w$} ", c, w = width));
        }
        text.push_str("  recall\n");
        for (t, row) in shown.confusion.iter().enumerate() {
            text.push_str(&format!("{:>w$} ", model.classes[t], w = width));
            for v in row {
                text.push_str(&format!("{:>w$} ", v, w = width));
            }
            text.push_str(&format!("  {:.3}\n", shown.recall[t]));
        }

        text.push_str("\nSub-models (score >= threshold predicts the first class)\n");
        for (idx, s) in model.submodels.iter().enumerate() {
            let negative = s
                .negative
                .map(|c| model.classes[c].clone())
                .unwrap_or_else(|| "rest".to_string());
            let mut terms: Vec<String> = s
                .individual
                .features
                .iter()
                .map(|(f, coef)| {
                    let name = self
                        .train_data
                        .features
                        .get(*f)
                        .cloned()
                        .unwrap_or_else(|| f.to_string());
                    format!("{}{}", if *coef >= 0 { "+" } else { "-" }, name)
                })
                .collect();
            terms.sort();
            let test = self
                .test_metrics
                .as_ref()
                .map(|m| {
                    format!(
                        " test_auc={:.3} test_accuracy={:.3}",
                        m.submodel_auc[idx], m.submodel_accuracy[idx]
                    )
                })
                .unwrap_or_default();
            let (train_auc, train_acc) = (
                self.train_metrics.submodel_auc[idx],
                self.train_metrics.submodel_accuracy[idx],
            );
            text.push_str(&format!(
                "  {} vs {}: k={} train_auc={:.3} train_accuracy={:.3}{} threshold={:.4}  [{}]\n",
                model.classes[s.positive],
                negative,
                s.individual.k,
                train_auc,
                train_acc,
                test,
                s.individual.cls.threshold,
                terms.join(" ")
            ));
        }

        if let Some(test) = &self.test_metrics {
            text.push_str(&format!(
                "\nQUALITY train_accuracy={:.6} test_accuracy={:.6} test_balanced_accuracy={:.6} test_macro_f1={:.6}\n",
                self.train_metrics.accuracy, test.accuracy, test.balanced_accuracy, test.macro_f1
            ));
        }
        text
    }

    /// Saves the experiment as JSON.
    pub fn save_json<P: AsRef<std::path::Path>>(
        &self,
        path: P,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let file = std::fs::File::create(path)?;
        serde_json::to_writer(std::io::BufWriter::new(file), self)?;
        Ok(())
    }

    /// Loads an experiment saved with [`MulticlassExperiment::save_json`].
    pub fn load_json<P: AsRef<std::path::Path>>(
        path: P,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(path)?;
        Ok(serde_json::from_reader(std::io::BufReader::new(file))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const OVO3: [(usize, Option<usize>); 3] = [(1, Some(0)), (2, Some(0)), (2, Some(1))];
    const OVA3: [(usize, Option<usize>); 3] = [(0, None), (1, None), (2, None)];
    const FLAT: [f64; 3] = [1.0 / 3.0; 3];

    fn one(
        margins: [f64; 3],
        pairs: &[(usize, Option<usize>)],
        aggregation: MulticlassAggregation,
        priors: &[f64],
    ) -> usize {
        let m: Vec<Vec<f64>> = margins.iter().map(|v| vec![*v]).collect();
        aggregate(&m, pairs, 3, aggregation, priors)[0]
    }

    #[test]
    fn class_pairs_ovo_and_ova() {
        assert_eq!(class_pairs(3, MulticlassStrategy::ovo), OVO3.to_vec());
        assert_eq!(class_pairs(3, MulticlassStrategy::ova), OVA3.to_vec());
        assert_eq!(class_pairs(4, MulticlassStrategy::ovo).len(), 6);
    }

    #[test]
    fn ovo_clear_majority() {
        // 1 beats 0, 0 beats 2 is false (2 beats 0)... margins: (1v0)=+1, (2v0)=-1, (2v1)=-1
        // votes: class1 gets 2 (first and third), class0 gets 1.
        for agg in [
            MulticlassAggregation::vote,
            MulticlassAggregation::vote_tie_break,
        ] {
            assert_eq!(one([1.0, -1.0, -1.0], &OVO3, agg, &FLAT), 1);
        }
    }

    #[test]
    fn ovo_cycle_is_broken_by_confidence() {
        // 1 beats 0 (0.2), 0 beats 2 (3.0), 2 beats 1 (0.5): one vote each.
        let margins = [0.2, -3.0, 0.5];
        assert_eq!(
            one(margins, &OVO3, MulticlassAggregation::vote_tie_break, &FLAT),
            0
        );
    }

    #[test]
    fn ovo_plain_vote_tie_goes_to_prior_then_index() {
        let margins = [0.2, -3.0, 0.5];
        assert_eq!(
            one(
                margins,
                &OVO3,
                MulticlassAggregation::vote,
                &[0.2, 0.3, 0.5]
            ),
            2
        );
        assert_eq!(one(margins, &OVO3, MulticlassAggregation::vote, &FLAT), 0);
    }

    #[test]
    fn ovo_maximization_uses_signed_sums() {
        // signed: class0 = -0.2 + 3.0 = 2.8, class1 = 0.2 - 0.5, class2 = -3.0 + 0.5
        assert_eq!(
            one(
                [0.2, -3.0, 0.5],
                &OVO3,
                MulticlassAggregation::maximization,
                &FLAT
            ),
            0
        );
    }

    #[test]
    fn ova_single_claim_wins() {
        for agg in [
            MulticlassAggregation::vote,
            MulticlassAggregation::vote_tie_break,
            MulticlassAggregation::maximization,
        ] {
            assert_eq!(one([-1.0, 2.0, -0.5], &OVA3, agg, &FLAT), 1);
        }
    }

    #[test]
    fn ova_several_claims_use_confidence() {
        let margins = [0.5, 2.0, -1.0];
        assert_eq!(
            one(margins, &OVA3, MulticlassAggregation::vote_tie_break, &FLAT),
            1
        );
        // Plain vote cannot separate the two claimants: prior decides.
        assert_eq!(
            one(
                margins,
                &OVA3,
                MulticlassAggregation::vote,
                &[0.6, 0.2, 0.2]
            ),
            0
        );
    }

    #[test]
    fn ova_no_claim_takes_least_negative() {
        let margins = [-2.0, -0.1, -1.0];
        assert_eq!(
            one(margins, &OVA3, MulticlassAggregation::vote_tie_break, &FLAT),
            1
        );
        assert_eq!(
            one(margins, &OVA3, MulticlassAggregation::maximization, &FLAT),
            1
        );
        // Plain vote has no information: the most frequent class.
        assert_eq!(
            one(
                margins,
                &OVA3,
                MulticlassAggregation::vote,
                &[0.2, 0.2, 0.6]
            ),
            2
        );
    }

    #[test]
    fn prediction_does_not_depend_on_other_samples() {
        let together = aggregate(
            &[vec![0.2, 5.0], vec![-3.0, 1.0], vec![0.5, -4.0]],
            &OVO3,
            3,
            MulticlassAggregation::vote_tie_break,
            &FLAT,
        );
        let alone = one(
            [0.2, -3.0, 0.5],
            &OVO3,
            MulticlassAggregation::vote_tie_break,
            &FLAT,
        );
        assert_eq!(together[0], alone);
    }

    #[test]
    fn metrics_on_a_known_confusion_matrix() {
        // true:  0 0 0 0 1 1 1 2 2 2, plus one unlabelled sample
        let y = vec![0., 0., 0., 0., 1., 1., 1., 2., 2., 2., UNKNOWN_CLASS];
        let predicted = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0];
        let m = compute_metrics(&predicted, &y, 3);
        assert_eq!(m.n, 10);
        assert_eq!(
            m.confusion,
            vec![vec![3, 1, 0], vec![0, 2, 1], vec![1, 0, 2]]
        );
        assert!((m.accuracy - 0.7).abs() < 1e-12);
        let recall = [0.75, 2.0 / 3.0, 2.0 / 3.0];
        let precision = [0.75, 2.0 / 3.0, 2.0 / 3.0];
        let f1: f64 = recall
            .iter()
            .zip(precision.iter())
            .map(|(r, p)| 2.0 * r * p / (r + p))
            .sum::<f64>()
            / 3.0;
        assert!((m.balanced_accuracy - recall.iter().sum::<f64>() / 3.0).abs() < 1e-12);
        assert!((m.macro_f1 - f1).abs() < 1e-12);
    }

    #[test]
    fn metrics_when_a_class_is_never_predicted() {
        let y = vec![0., 0., 1., 1., 2., 2.];
        let predicted = vec![0, 0, 1, 1, 0, 1];
        let m = compute_metrics(&predicted, &y, 3);
        assert_eq!(m.confusion[2], vec![1, 1, 0]);
        assert!((m.accuracy - 4.0 / 6.0).abs() < 1e-12);
        assert_eq!(m.precision[2], 0.0);
        assert_eq!(m.recall[2], 0.0);
        assert!((m.balanced_accuracy - 2.0 / 3.0).abs() < 1e-12);
    }

    fn toy_multiclass() -> Data {
        let mut data = Data::new();
        data.multiclass = true;
        data.classes = vec!["a".into(), "b".into(), "c".into()];
        data.features = vec!["f0".into(), "f1".into()];
        data.feature_len = 2;
        data.y = vec![0., 1., 2., UNKNOWN_CLASS, 2., 0.];
        data.sample_len = data.y.len();
        data.samples = (0..data.sample_len).map(|i| format!("s{}", i)).collect();
        for i in 0..data.sample_len {
            data.X.insert((i, 0), i as f64);
        }
        data
    }

    #[test]
    fn binary_view_one_vs_one() {
        let data = toy_multiclass();
        let view = binary_view(&data, 2, Some(0));
        assert!(!view.multiclass);
        assert_eq!(view.classes, vec!["a", "c"]);
        assert_eq!(view.samples, vec!["s0", "s2", "s4", "s5"]);
        assert_eq!(view.y, vec![0., 1., 1., 0.]);
        assert_eq!(view.X.get(&(1, 0)), Some(&2.0));
    }

    #[test]
    fn binary_view_one_vs_all_drops_only_unlabelled() {
        let data = toy_multiclass();
        let view = binary_view(&data, 1, None);
        assert_eq!(view.classes, vec!["rest", "b"]);
        assert_eq!(view.sample_len, 5);
        assert_eq!(view.y, vec![0., 1., 0., 0., 0.]);
    }

    /// Three classes of `per_class` samples; class `c` is marked by features `2c` and
    /// `2c + 1`, high in that class only. Six more features are noise.
    fn marked_classes(per_class: usize, seed: u64) -> Data {
        use rand::Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut data = Data::new();
        data.multiclass = true;
        data.classes = vec!["a".into(), "b".into(), "c".into()];
        data.feature_len = 12;
        data.features = (0..12).map(|f| format!("f{}", f)).collect();
        data.sample_len = 3 * per_class;
        data.samples = (0..data.sample_len).map(|i| format!("s{}", i)).collect();
        data.y = (0..data.sample_len)
            .map(|i| (i / per_class) as f64)
            .collect();
        for i in 0..data.sample_len {
            let class = i / per_class;
            for f in 0..12 {
                let level = if f < 6 && f / 2 == class { 5.0 } else { 1.0 };
                data.X.insert((i, f), level + rng.gen::<f64>());
            }
        }
        data
    }

    fn beam_param() -> Param {
        let mut param = Param::default();
        param.general.task = Some(crate::param::TaskType::multiclass);
        param.general.algo = "beam".to_string();
        param.general.language = "bin,ter".to_string();
        param.general.data_type = "raw".to_string();
        param.general.thread_number = 2;
        param.general.display_colorful = false;
        param.data.feature_minimal_prevalence_pct = 0.0;
        param.beam.k_start = 1;
        param.beam.k_stop = 2;
        param.beam.max_nb_of_models = 500;
        param
    }

    fn run(data: Data, test: Option<Data>, param: &Param) -> MulticlassExperiment {
        run_multiclass_on_data(data, test, param, Arc::new(AtomicBool::new(true)))
    }

    #[test]
    fn a_run_separates_marked_classes() {
        let exp = run(
            marked_classes(20, 1),
            Some(marked_classes(8, 2)),
            &beam_param(),
        );
        assert_eq!(exp.model.submodels.len(), 3);
        assert_eq!(exp.train_metrics.accuracy, 1.0);
        assert!(exp.test_metrics.as_ref().unwrap().accuracy >= 0.8);
        assert!(exp.cv.is_none());
    }

    #[test]
    fn cross_validation_scores_every_sample_once_on_a_model_that_did_not_see_it() {
        let mut param = beam_param();
        param.general.cv = true;
        param.cv.outer_folds = 4;
        let exp = run(marked_classes(20, 1), None, &param);

        let cv = exp.cv.as_ref().expect("cross-validation was asked for");
        assert_eq!(cv.folds.len(), 4);
        // the folds partition the 60 samples, class proportions kept
        assert_eq!(
            cv.folds.iter().map(|f| f.valid_metrics.n).sum::<usize>(),
            60
        );
        for fold in &cv.folds {
            assert_eq!(fold.valid_metrics.n + fold.train_metrics.n, 60);
            assert_eq!(fold.valid_metrics.n, 15);
            let per_class: Vec<usize> = fold
                .valid_metrics
                .confusion
                .iter()
                .map(|row| row.iter().sum())
                .collect();
            assert_eq!(per_class, vec![5, 5, 5]);
            assert_eq!(fold.model.submodels.len(), 3);
        }
        let accuracies: Vec<f64> = cv.folds.iter().map(|f| f.valid_metrics.accuracy).collect();
        let mean = accuracies.iter().sum::<f64>() / 4.0;
        assert!((cv.accuracy.mean - mean).abs() < 1e-12);
        assert!(cv.accuracy.mean >= 0.8 && cv.accuracy.sd >= 0.0);
        assert_eq!(cv.train_accuracy.mean, 1.0);

        // the final model is still learned on all the samples
        assert_eq!(exp.train_metrics.n, 60);
        assert!(exp.display_results().contains("Cross-validation (4 folds"));
    }

    #[test]
    fn cross_validation_is_reproducible() {
        let mut param = beam_param();
        param.general.cv = true;
        param.cv.outer_folds = 3;
        let first = run(marked_classes(12, 3), None, &param);
        let second = run(marked_classes(12, 3), None, &param);
        assert!(first.cv == second.cv);
        assert!(first.model == second.model);
    }

    /// Like `marked_classes`, with one more variable (12) high in classes b and c:
    /// it separates a from b and a from c, so two one-vs-one sub-models can share it.
    fn classes_with_a_shared_marker(per_class: usize, seed: u64) -> Data {
        use rand::Rng;
        let mut rng = ChaCha8Rng::seed_from_u64(seed + 100);
        let mut data = marked_classes(per_class, seed);
        data.feature_len = 13;
        data.features.push("f12".into());
        for i in 0..data.sample_len {
            let level = if i / per_class == 0 { 1.0 } else { 9.0 };
            data.X.insert((i, 12), level + rng.gen::<f64>());
        }
        data
    }

    fn supports(exp: &MulticlassExperiment) -> Vec<BTreeSet<usize>> {
        exp.model
            .submodels
            .iter()
            .map(|s| s.individual.features.keys().copied().collect())
            .collect()
    }

    #[test]
    fn unconstrained_is_the_default_and_records_no_core() {
        let exp = run(classes_with_a_shared_marker(20, 1), None, &beam_param());
        assert_eq!(exp.model.sharing, MulticlassSharing::unconstrained);
        assert!(exp.model.core_features.is_empty());
    }

    #[test]
    fn fully_constrained_gives_every_sub_model_the_same_variables() {
        let free = run(classes_with_a_shared_marker(20, 1), None, &beam_param());
        let union: BTreeSet<usize> = supports(&free).into_iter().flatten().collect();

        let mut param = beam_param();
        param.multiclass.sharing = MulticlassSharing::fully_constrained;
        let exp = run(classes_with_a_shared_marker(20, 1), None, &param);
        for support in supports(&exp) {
            assert_eq!(support, union);
        }
        assert_eq!(
            exp.model.core_features,
            union.iter().copied().collect::<Vec<_>>()
        );
        assert_eq!(exp.model.k(), union.len());
        // signs follow the association in each sub-problem: the marker of the positive
        // class is positive, the marker of the negative class negative
        for sub in &exp.model.submodels {
            for (&f, &sign) in &sub.individual.features {
                if f < 6 && f / 2 == sub.positive {
                    assert_eq!(
                        sign, 1,
                        "feature {} in {} vs {:?}",
                        f, sub.positive, sub.negative
                    );
                }
                if f < 6 && Some(f / 2) == sub.negative {
                    assert_eq!(
                        sign, -1,
                        "feature {} in {} vs {:?}",
                        f, sub.positive, sub.negative
                    );
                }
            }
            assert!(sub.margin_sd > 0.0);
        }
        assert!(exp.display_results().contains("Sharing: fully_constrained"));
    }

    #[test]
    fn semi_constrained_puts_the_shared_variables_in_every_sub_model() {
        let free = run(classes_with_a_shared_marker(20, 1), None, &beam_param());
        let before = supports(&free);
        let mut seen: HashMap<usize, usize> = HashMap::new();
        for support in &before {
            for &f in support {
                *seen.entry(f).or_insert(0) += 1;
            }
        }
        let core: BTreeSet<usize> = seen
            .iter()
            .filter(|(_, &n)| n >= 2)
            .map(|(&f, _)| f)
            .collect();
        assert!(
            !core.is_empty(),
            "the data are built so that sub-models share a variable"
        );

        let mut param = beam_param();
        param.multiclass.sharing = MulticlassSharing::semi_constrained;
        let exp = run(classes_with_a_shared_marker(20, 1), None, &param);
        assert_eq!(
            exp.model.core_features,
            core.iter().copied().collect::<Vec<_>>()
        );
        for (s, support) in supports(&exp).iter().enumerate() {
            assert!(support.is_superset(&core));
            // what is not core comes from the sub-model's own search, within the size limit
            assert!(support.difference(&core).all(|f| before[s].contains(f)));
            assert!(support.len() <= param.beam.k_stop.max(before[s].len()));
        }
        assert_eq!(exp.train_metrics.accuracy, 1.0);
    }

    #[test]
    fn semi_constrained_without_a_shared_variable_changes_nothing() {
        let mut param = beam_param();
        param.beam.k_stop = 1;
        let free = run(marked_classes(20, 1), None, &param);
        let shared = free.model.shared_features();
        param.multiclass.sharing = MulticlassSharing::semi_constrained;
        let exp = run(marked_classes(20, 1), None, &param);
        if shared.is_empty() {
            assert!(exp.model.core_features.is_empty());
            assert_eq!(supports(&exp), supports(&free));
        }
    }

    #[test]
    fn sharing_parses_from_yaml() {
        let param: Param =
            serde_yaml::from_str("multiclass:\n  sharing: semi_constrained\n").unwrap();
        assert_eq!(
            param.multiclass.sharing,
            MulticlassSharing::semi_constrained
        );
        assert_eq!(
            Param::default().multiclass.sharing,
            MulticlassSharing::unconstrained
        );
    }
}
