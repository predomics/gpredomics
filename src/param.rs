use crate::data::PreselectionMethod;
use crate::experiment::ImportanceAggregation;
use crate::multiclass::{MulticlassAggregation, MulticlassSharing, MulticlassStrategy};
use crate::{beam::BeamMethod, voting::VotingMethod};
use log::warn;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::error::Error;

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(non_camel_case_types)]
/// Fit function options for model evaluation
pub enum FitFunction {
    /// Area Under the Curve (AUC) of the Receiver Operating Characteristic (ROC)
    auc,
    /// True Positive Rate (TPR), also known as Sensitivity.
    sensitivity,
    /// True Negative Rate (TNR), also known as Specificity.
    specificity,
    /// Matthews Correlation Coefficient (MCC)
    mcc,
    /// Harmonic mean of precision and recall (F1 Score)
    f1_score,
    /// Negative Predictive Value (NPV)
    npv,
    /// Positive Predictive Value (PPV)
    ppv,
    /// Geometric Mean of sensitivity and specificity
    g_mean,
    /// Spearman rank correlation (regression mode)
    spearman,
    /// Pearson linear correlation coefficient
    pearson,
    /// Root Mean Squared Error (regression mode, negated so higher = better)
    rmse,
    /// Mutual Information (regression/classification)
    mutual_information,
}

impl FitFunction {
    /// Returns true for the fit functions that score a continuous target
    /// (spearman, pearson, rmse, mutual_information).
    pub fn is_regression(&self) -> bool {
        matches!(
            self,
            FitFunction::spearman
                | FitFunction::pearson
                | FitFunction::rmse
                | FitFunction::mutual_information
        )
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
/// Kind of learning problem the engine is asked to solve
pub enum TaskType {
    /// Two-class classification (y coded 0/1)
    binary,
    /// Continuous target
    regression,
    /// Classification with more than two classes
    multiclass,
}

/// Confidence interval methods for Family of Best Models (FBM) selection.
///
/// Different methods provide different trade-offs between coverage probability
/// and interval width when constructing a binomial CI around the best model's
/// accuracy score.
///
/// # References
///
/// - **Wilson (1927)**: Wilson, E.B. "Probable Inference, the Law of Succession,
///   and Statistical Inference." *J. Amer. Statist. Assoc.* 22(158):209–212.
///   doi:[10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953)
///
/// - **Agresti & Coull (1998)**: Agresti, A. & Coull, B.A. "Approximate is Better
///   than 'Exact' for Interval Estimation of Binomial Proportions." *The American
///   Statistician* 52(2):119–126.
///   doi:[10.1080/00031305.1998.10480550](https://doi.org/10.1080/00031305.1998.10480550)
///
/// - **Brown, Cai & DasGupta (2001)**: Brown, L.D., Cai, T.T. & DasGupta, A.
///   "Interval Estimation for a Binomial Proportion." *Statistical Science*
///   16(2):101–133. doi:[10.1214/ss/1009213286](https://doi.org/10.1214/ss/1009213286)
///
/// - **Clopper & Pearson (1934)**: Clopper, C.J. & Pearson, E.S. "The Use of
///   Confidence or Fiducial Limits Illustrated in the Case of the Binomial."
///   *Biometrika* 26(4):404–413. doi:[10.2307/2331986](https://doi.org/10.2307/2331986)
///
/// The default is **Wilson**, following the recommendation of Brown et al. (2001)
/// who showed it provides the best coverage across all sample sizes and proportions.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(non_camel_case_types)]
pub enum FbmCIMethod {
    /// Wald (normal approximation): `p ± z * sqrt(p(1-p)/n)`.
    /// Simplest method but has poor coverage near p=0 or p=1.
    wald,
    /// Wald with continuity correction: `p ± (0.5/n + z * sqrt(p(1-p)/n))`.
    /// Slightly wider than Wald; improves discrete-to-continuous approximation.
    #[serde(alias = "blaise")]
    wald_continuity,
    /// Wilson score interval (default, recommended). Always within [0,1],
    /// near-nominal coverage for all n and p. Wilson (1927).
    wilson,
    /// Agresti-Coull adjusted Wald: Wald on pseudo-count p̃ = (x + z²/2)/(n + z²).
    /// Close to Wilson, simpler derivation. Agresti & Coull (1998).
    agresti_coull,
    /// Clopper-Pearson exact interval via Beta distribution quantiles.
    /// Conservative (guaranteed ≥ nominal coverage), widest intervals. Clopper & Pearson (1934).
    /// Pearson linear correlation coefficient
    clopper_pearson,
}

/// GPU memory management policies
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum GpuMemoryPolicy {
    /// Strict memory management policy.
    Strict,
    /// Adapt used memory according to available resources.
    Adaptive,
    /// Maximize used memory usage for optimal performance.
    Performance,
}

/// Main parameter structure encompassing all configuration sections
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Param {
    /// General parameters section
    #[serde(default)]
    pub general: General,

    /// Data loading and prefiltering parameters section
    #[serde(default)]
    pub data: Data,

    /// Cross-validation parameters section
    #[serde(default)]
    pub cv: CV,

    /// Multiclass parameters section (used when `general.task` is multiclass)
    #[serde(default)]
    pub multiclass: Multiclass,

    /// Genetic Algorithm parameters section
    #[serde(default)]
    pub ga: GA,

    /// Beam search parameters section
    #[serde(default)]
    pub beam: BEAM,

    /// MCMC parameters section
    #[serde(default)]
    pub mcmc: MCMC,

    /// Ant Colony Optimization parameters section
    #[serde(default)]
    pub aco: ACO,

    /// Simulated Annealing parameters section
    #[serde(default)]
    pub sa: SA,

    /// LASSO/Elastic Net parameters section
    #[serde(default)]
    pub lasso: LASSO,

    /// Iterated Local Search parameters section
    #[serde(default)]
    pub ils: ILS,

    /// Voting ensemble parameters section
    #[serde(default)]
    pub voting: Voting,

    /// Feature importance computation parameters section
    #[serde(default)]
    pub importance: Importance,

    /// GPU memory management parameters section
    #[serde(default)]
    pub gpu: GPU,

    /// Experimental features section
    #[serde(default)]
    pub experimental: Experimental,

    /// Internal tag for parameter source identification
    #[serde(skip)]
    pub tag: String,
}

/// General parameters
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct General {
    #[serde(default = "seed_default")]
    pub seed: u64,
    #[serde(default = "algorithm_default")]
    pub algo: String,
    #[serde(default = "language_default")]
    pub language: String,
    #[serde(default = "data_type_default")]
    pub data_type: String,
    #[serde(default = "data_type_epsilon_default")]
    pub data_type_epsilon: f64,
    #[serde(default = "one_default")]
    pub thread_number: usize,
    #[serde(default = "log_base_default")]
    pub log_base: String,
    #[serde(default = "log_suffix_default")]
    pub log_suffix: String,
    #[serde(default = "log_level_default")]
    pub log_level: String,
    #[serde(default = "fit_default")]
    pub fit: FitFunction,
    #[serde(default = "zero_default")]
    pub k_penalty: f64,
    #[serde(default = "zero_default")]
    pub fr_penalty: f64,
    #[serde(default = "zero_default")]
    pub bias_penalty: f64,
    #[serde(default = "threshold_ci_penalty_default")]
    pub threshold_ci_penalty: f64,
    #[serde(default = "threshold_ci_alpha_default")]
    pub threshold_ci_alpha: f64,
    #[serde(default = "uzero_default")]
    pub threshold_ci_n_bootstrap: usize,
    #[serde(default = "threshold_ci_frac_default")]
    pub threshold_ci_frac_bootstrap: f64,
    #[serde(default = "zero_default")]
    pub user_penalties_weight: f64,
    #[serde(default = "n_model_to_display_default")]
    pub n_model_to_display: u32,
    #[serde(default = "false_default")]
    pub gpu: bool,
    #[serde(default = "false_default")]
    pub cv: bool,
    #[serde(default = "true_default")]
    pub display_colorful: bool,
    #[serde(default = "feature_keep_trace_default")]
    pub keep_trace: bool,
    #[serde(default = "save_experiment_default")]
    pub save_exp: String,
    #[serde(default = "false_default")]
    pub csv_report: bool,
    /// Learning task. When absent it is inferred from `fit`
    /// (regression fit functions imply regression, anything else binary).
    #[serde(default)]
    pub task: Option<TaskType>,
}

impl General {
    /// The learning task: the explicit `task` if set, otherwise inferred from `fit`.
    pub fn task_type(&self) -> TaskType {
        match self.task {
            Some(task) => task,
            None if self.fit.is_regression() => TaskType::regression,
            None => TaskType::binary,
        }
    }

    /// True when the task is regression.
    pub fn is_regression(&self) -> bool {
        self.task_type() == TaskType::regression
    }

    /// True when the task is multiclass classification.
    pub fn is_multiclass(&self) -> bool {
        self.task_type() == TaskType::multiclass
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct Data {
    #[serde(default = "empty_string")]
    pub X: String,
    #[serde(default = "empty_string")]
    pub y: String,
    #[serde(default = "empty_string")]
    pub Xtest: String,
    #[serde(default = "empty_string")]
    pub ytest: String,
    #[serde(default = "true_default")] // for retrocompatibility
    pub features_in_rows: bool,
    #[serde(default = "holdout_ratio_default")]
    pub holdout_ratio: f64,
    #[serde(default = "uzero_default")]
    pub max_features_per_class: usize,
    #[serde(default = "feature_selection_method_default")]
    pub feature_selection_method: PreselectionMethod,
    #[serde(default = "feature_minimal_prevalence_pct_default")]
    pub feature_minimal_prevalence_pct: f64,
    #[serde(default = "feature_maximal_adj_pvalue_default")]
    pub feature_maximal_adj_pvalue: f64,
    #[serde(default = "zero_default")]
    pub feature_minimal_feature_value: f64,
    #[serde(default = "feature_minimal_log_abs_bayes_factor_default")]
    pub feature_minimal_log_abs_bayes_factor: f64,
    #[serde(default = "false_default")]
    pub inverse_classes: bool,
    #[serde(default = "uzero_default")]
    pub n_validation_samples: usize,
    #[serde(default = "class_names_default")]
    pub classes: Vec<String>,
    #[serde(default = "empty_string")]
    pub feature_annotations: String,
    #[serde(default = "empty_string")]
    pub sample_annotations: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct CV {
    #[serde(default = "folds_default")]
    pub inner_folds: usize,
    #[serde(default = "zero_default")]
    pub overfit_penalty: f64,
    #[serde(default = "uzero_default")]
    pub resampling_inner_folds_epochs: usize,
    #[serde(default = "folds_default")]
    pub outer_folds: usize,
    #[serde(default = "false_default")]
    pub fit_on_valid: bool,
    #[serde(default = "best_models_ci_alpha_default")]
    pub cv_best_models_ci_alpha: f64,
    #[serde(default = "fbm_ci_method_default")]
    pub cv_fbm_ci_method: FbmCIMethod,
    #[serde(default = "empty_string")]
    pub stratify_by: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct Voting {
    #[serde(default = "false_default")]
    pub vote: bool,
    #[serde(default = "true_default")]
    pub use_fbm: bool,
    #[serde(default = "half_default")]
    pub min_perf: f64,
    #[serde(default = "diversity_voting_default")]
    pub min_diversity: f64,
    #[serde(default = "best_models_ci_alpha_default")]
    pub fbm_ci_alpha: f64,
    #[serde(default = "fbm_ci_method_default")]
    pub fbm_ci_method: FbmCIMethod,
    #[serde(default = "voting_default")]
    pub method: VotingMethod,
    #[serde(default = "half_default")]
    pub method_threshold: f64,
    #[serde(default = "zero_default")]
    pub threshold_windows_pct: f64,
    #[serde(default = "false_default")]
    pub complete_display: bool,
    #[serde(default = "false_default")]
    pub prune_before_voting: bool,
    #[serde(default = "uzero_default")]
    pub min_experts: usize,
    #[serde(default = "uzero_default")]
    pub max_experts: usize,
    /// Enable specialized weighting: experts are classified as PositiveSpecialist,
    /// NegativeSpecialist, Balanced, or Ineffective based on their sensitivity/specificity.
    /// Specialists only vote on their class; Balanced experts vote on both.
    #[serde(default = "false_default")]
    pub specialized: bool,
    /// Sensitivity threshold for specialist classification (default 0.7).
    /// Experts with sensitivity >= threshold are positive specialists.
    #[serde(default = "specialist_threshold_default")]
    pub specialized_sensitivity_threshold: f64,
    /// Specificity threshold for specialist classification (default 0.7).
    /// Experts with specificity >= threshold are negative specialists.
    #[serde(default = "specialist_threshold_default")]
    pub specialized_specificity_threshold: f64,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct GA {
    #[serde(default = "pop_size_default")]
    pub population_size: u32,
    #[serde(default = "max_epochs_default")]
    pub max_epochs: usize,
    #[serde(default = "min_epochs_default")]
    pub min_epochs: usize,
    #[serde(default = "max_age_best_model_default")]
    pub max_age_best_model: usize,
    #[serde(default = "one_default")]
    #[serde(alias = "kmin")]
    pub k_min: usize,
    #[serde(default = "k_max_default")]
    #[serde(alias = "kmax")]
    pub k_max: usize,
    #[serde(default = "ga_elite_pct_default")]
    pub select_elite_pct: f64,
    #[serde(default = "zero_default")]
    pub select_niche_pct: f64,
    #[serde(default = "ga_random_pct_default")]
    pub select_random_pct: f64,
    #[serde(default = "ga_mut_children_pct_default")]
    pub mutated_children_pct: f64,
    #[serde(default = "ga_mut_features_pct_default")]
    pub mutated_features_pct: f64,
    #[serde(default = "ga_mut_non_null_pct_default")]
    pub mutation_non_null_chance_pct: f64,
    #[serde(default = "zero_default")]
    pub forced_diversity_pct: f64,
    #[serde(default = "uzero_default")]
    pub forced_diversity_epochs: usize,
    #[serde(default = "zero_default")]
    pub random_sampling_pct: f64,
    #[serde(default = "one_default")]
    pub random_sampling_epochs: usize,
    #[serde(default = "uzero_default")]
    pub n_epochs_before_global: usize,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct BEAM {
    #[serde(default = "beam_method_default")]
    pub method: BeamMethod,
    #[serde(default = "one_default")]
    #[serde(alias = "kmin")]
    pub k_start: usize,
    #[serde(default = "k_max_default")]
    #[serde(alias = "kmax")]
    pub k_stop: usize,
    #[serde(default = "best_models_criterion_default")]
    pub best_models_criterion: f64,
    #[serde(default = "fbm_ci_method_default")]
    pub fbm_ci_method: FbmCIMethod,
    #[serde(default = "max_nb_of_models_default")]
    pub max_nb_of_models: usize,
    /// OR languages only: maximum number of features in one disjunctive clause (0 = no limit)
    #[serde(default = "max_clause_size_default")]
    pub max_clause_size: usize,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct MCMC {
    #[serde(default = "n_iter_default")]
    pub n_iter: usize,
    #[serde(default = "n_burn_default")]
    pub n_burn: usize,
    #[serde(default = "lambda_default")]
    pub lambda: f64,
    #[serde(default = "nmin_default")]
    pub nmin: u32,
    #[serde(default = "empty_string")]
    pub save_trace_outdir: String,
    /// MCMC method: "sbs" (Sequential Backward Selection, default) or "gibbs" (joint variable selection)
    #[serde(default = "mcmc_method_default")]
    pub method: String,
    /// Prior inclusion probability per feature for Gibbs variable selection.
    /// Controls expected model size: E[k] = p0 × n_features.
    /// Lower = sparser models. Default 0.1.
    #[serde(default = "mcmc_p0_default")]
    pub p0: f64,
    /// Number of parallel MCMC chains. Default 1 (single chain, recommended by Vadim).
    /// Only increase when n_iter is large enough (>2000) for each chain to converge.
    #[serde(default = "mcmc_n_chains_default")]
    pub n_chains: usize,
}

/// Ant Colony Optimization parameters
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct ACO {
    /// Number of ants (solutions constructed per iteration)
    #[serde(default = "aco_n_ants_default")]
    pub n_ants: usize,
    /// Maximum number of iterations
    #[serde(default = "aco_max_iterations_default")]
    pub max_iterations: usize,
    /// Minimum iterations before early stopping
    #[serde(default = "ten_default")]
    pub min_iterations: usize,
    /// Pheromone importance exponent (α)
    #[serde(default = "one_f64_default")]
    pub alpha: f64,
    /// Heuristic information importance exponent (β)
    #[serde(default = "aco_beta_default")]
    pub beta: f64,
    /// Pheromone evaporation rate (ρ ∈ [0,1])
    #[serde(default = "aco_rho_default")]
    pub rho: f64,
    /// Minimum pheromone value (MMAS)
    #[serde(default = "aco_tau_min_default")]
    pub tau_min: f64,
    /// Maximum pheromone value (MMAS)
    #[serde(default = "one_f64_default")]
    pub tau_max: f64,
    /// Extra pheromone weight for global-best ant
    #[serde(default = "aco_elite_weight_default")]
    pub elite_weight: f64,
    /// Minimum number of features per model
    #[serde(default = "one_default")]
    #[serde(alias = "kmin")]
    pub k_min: usize,
    /// Maximum number of features per model (0 = no limit)
    #[serde(default = "k_max_default")]
    #[serde(alias = "kmax")]
    pub k_max: usize,
    /// Early stopping: max generations without improvement
    #[serde(default = "ten_default")]
    pub max_age_best_model: usize,
}

/// Simulated Annealing parameters
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct SA {
    /// Initial temperature (higher = more exploration)
    #[serde(default = "one_f64_default")]
    pub initial_temperature: f64,
    /// Cooling rate per iteration (T *= cooling_rate)
    #[serde(default = "sa_cooling_rate_default")]
    pub cooling_rate: f64,
    /// Stop when temperature drops below this
    #[serde(default = "sa_min_temp_default")]
    pub min_temperature: f64,
    /// Maximum number of iterations
    #[serde(default = "sa_max_iterations_default")]
    pub max_iterations: usize,
    /// Iterations between snapshots (for generation_tracking)
    #[serde(default = "sa_snapshot_interval_default")]
    pub snapshot_interval: usize,
    /// Minimum number of features per model
    #[serde(default = "one_default")]
    #[serde(alias = "kmin")]
    pub k_min: usize,
    /// Maximum number of features per model (0 = no limit)
    #[serde(default = "k_max_default")]
    #[serde(alias = "kmax")]
    pub k_max: usize,
}

/// LASSO/Elastic Net parameters (coordinate descent along regularization path)
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct LASSO {
    /// Minimum regularization parameter (least regularization = most features)
    #[serde(default = "lasso_alpha_min_default")]
    pub alpha_min: f64,
    /// Maximum regularization parameter (most regularization = fewest features)
    #[serde(default = "one_f64_default")]
    pub alpha_max: f64,
    /// Number of alpha values along the regularization path
    #[serde(default = "lasso_n_alphas_default")]
    pub n_alphas: usize,
    /// Maximum coordinate descent iterations per alpha
    #[serde(default = "lasso_max_iter_default")]
    pub max_iter: usize,
    /// Convergence tolerance
    #[serde(default = "lasso_tol_default")]
    pub tolerance: f64,
    /// L1/L2 mixing ratio (1.0 = pure LASSO, 0.0 = pure Ridge, between = Elastic Net)
    #[serde(default = "one_f64_default")]
    pub l1_ratio: f64,
}

/// Iterated Local Search parameters
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct ILS {
    /// Maximum number of perturbate-and-local-search iterations
    #[serde(default = "ils_max_iterations_default")]
    pub max_iterations: usize,
    /// Number of random moves per perturbation (larger = more exploration)
    #[serde(default = "ils_perturbation_size_default")]
    pub perturbation_size: usize,
    /// Maximum steps per local search phase
    #[serde(default = "ils_local_search_steps_default")]
    pub local_search_steps: usize,
    /// Stop after this many iterations without improvement
    #[serde(default = "ils_max_no_improve_default")]
    pub max_no_improve: usize,
    /// Iterations between snapshots
    #[serde(default = "sa_snapshot_interval_default")]
    pub snapshot_interval: usize,
    /// Minimum features per model
    #[serde(default = "one_default")]
    #[serde(alias = "kmin")]
    pub k_min: usize,
    /// Maximum features per model
    #[serde(default = "k_max_default")]
    #[serde(alias = "kmax")]
    pub k_max: usize,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct GPU {
    #[serde(default = "memory_policy_default")]
    pub memory_policy: GpuMemoryPolicy,
    #[serde(default = "max_total_memory_mb_default")]
    pub max_total_memory_mb: u64,
    #[serde(default = "max_buffer_size_mb_default")]
    pub max_buffer_size_mb: u32,
    #[serde(default = "fallback_to_cpu_default")]
    pub fallback_to_cpu: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct Importance {
    #[serde(default = "false_default")]
    pub compute_importance: bool,
    #[serde(default = "n_permutations_mda_default")]
    pub n_permutations_mda: usize,
    #[serde(default = "false_default")]
    pub scaled_importance: bool,
    #[serde(default = "importance_aggregation_default")]
    pub importance_aggregation: ImportanceAggregation,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct Experimental {}

// Default section definitions

impl Default for General {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for Data {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for Importance {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for Voting {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for CV {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for GA {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for BEAM {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for MCMC {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for ACO {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for SA {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for LASSO {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for ILS {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for Experimental {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Default for GPU {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap_or_else(|_| GPU {
            memory_policy: memory_policy_default(),
            max_total_memory_mb: max_total_memory_mb_default(),
            max_buffer_size_mb: max_buffer_size_mb_default(),
            fallback_to_cpu: fallback_to_cpu_default(),
        })
    }
}

/// Multiclass parameters
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct Multiclass {
    /// Decomposition into binary problems: `ovo` (one per class pair) or `ova` (one per class).
    #[serde(default = "multiclass_strategy_default")]
    pub strategy: MulticlassStrategy,
    /// Rule combining the sub-models: `vote`, `vote_tie_break` or `maximization`.
    #[serde(default = "multiclass_aggregation_default")]
    pub aggregation: MulticlassAggregation,
    /// How far the sub-models must use the same variables: `unconstrained`,
    /// `semi_constrained` (a shared core) or `fully_constrained` (one support for all).
    #[serde(default)]
    pub sharing: MulticlassSharing,
}

fn multiclass_strategy_default() -> MulticlassStrategy {
    MulticlassStrategy::ovo
}
fn multiclass_aggregation_default() -> MulticlassAggregation {
    MulticlassAggregation::vote_tie_break
}

impl Default for Multiclass {
    fn default() -> Self {
        Multiclass {
            strategy: multiclass_strategy_default(),
            aggregation: multiclass_aggregation_default(),
            sharing: MulticlassSharing::default(),
        }
    }
}

impl Default for Param {
    fn default() -> Self {
        serde_json::from_value(serde_json::json!({})).unwrap()
    }
}

impl Param {
    /// Creates a new Param instance with default values
    pub fn new() -> Self {
        Self::default()
    }

    /// Saves param to a YAML file
    ///
    /// # Arguments
    ///
    /// * `param` - Reference to the Param struct to be saved.
    /// * `output_file` - Path to the output YAML file.
    ///
    /// # Returns
    ///
    /// * `Result<(), Box<dyn Error>>` - Ok if saving is successful, Err with an error otherwise.
    ///
    /// # Examples
    /// ```no_run
    /// # use gpredomics::param::Param;
    /// let params = Param::default();
    /// params.save("output_param.yaml")?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn save<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), Box<dyn Error>> {
        let yaml = serde_yaml::to_string(self)?;
        std::fs::write(path, yaml)?;
        Ok(())
    }
}

/// Checks for unknown parameters in the YAML file.
///
/// # Arguments
///
/// * `yaml_value` - The parsed YAML as a serde_yaml::Value.
///
/// # Returns
///
/// * `Result<(), String>` - Ok if no unknown parameters are found, Err with a message otherwise.
fn check_unknown_params(yaml_value: &serde_yaml::Value) -> Result<(), String> {
    // Define all valid parameter keys for each section
    let valid_general_keys: HashSet<&str> = [
        "seed",
        "algo",
        "language",
        "data_type",
        "epsilon",
        "thread_number",
        "log_base",
        "log_suffix",
        "log_level",
        "fit",
        "task",
        "k_penalty",
        "fr_penalty",
        "bias_penalty",
        "threshold_ci_penalty",
        "threshold_ci_alpha",
        "threshold_ci_n_bootstrap",
        "threshold_ci_frac_bootstrap",
        "user_feature_penalties_weight",
        "user_penalties_weight",
        "n_model_to_display",
        "gpu",
        "cv",
        "display_colorful",
        "keep_trace",
        "save_exp",
        "csv_report",
        "data_type_epsilon",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_data_keys: HashSet<&str> = [
        "X",
        "y",
        "Xtest",
        "ytest",
        "features_in_rows",
        "holdout_ratio",
        "max_features_per_class",
        "feature_selection_method",
        "feature_minimal_prevalence_pct",
        "feature_maximal_adj_pvalue",
        "feature_minimal_feature_value",
        "feature_minimal_log_abs_bayes_factor",
        "inverse_classes",
        "n_validation_samples",
        "classes",
        "feature_annotations",
        "sample_annotations",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_cv_keys: HashSet<&str> = [
        "inner_folds",
        "overfit_penalty",
        "resampling_inner_folds_epochs",
        "outer_folds",
        "fit_on_valid",
        "cv_best_models_ci_alpha",
        "cv_fbm_ci_method",
        "stratify_by",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_voting_keys: HashSet<&str> = [
        "vote",
        "use_fbm",
        "min_perf",
        "min_diversity",
        "fbm_ci_alpha",
        "method",
        "method_threshold",
        "threshold_windows_pct",
        "complete_display",
        "prune_before_voting",
        "fbm_ci_method",
        "min_experts",
        "max_experts",
        "specialized",
        "specialized_sensitivity_threshold",
        "specialized_specificity_threshold",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_ga_keys: HashSet<&str> = [
        "population_size",
        "max_epochs",
        "min_epochs",
        "max_age_best_model",
        "k_min",
        "kmin",
        "k_max",
        "kmax",
        "select_elite_pct",
        "select_niche_pct",
        "select_random_pct",
        "mutated_children_pct",
        "mutated_features_pct",
        "mutation_non_null_chance_pct",
        "forced_diversity_pct",
        "forced_diversity_epochs",
        "random_sampling_pct",
        "random_sampling_epochs",
        "n_epochs_before_global",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_beam_keys: HashSet<&str> = [
        "method",
        "k_start",
        "kmin",
        "k_stop",
        "kmax",
        "best_models_criterion",
        "fbm_ci_method",
        "max_nb_of_models",
        "max_clause_size",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_mcmc_keys: HashSet<&str> = [
        "n_iter",
        "n_burn",
        "lambda",
        "nmin",
        "save_trace_outdir",
        "method",
        "p0",
        "n_chains",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_aco_keys: HashSet<&str> = [
        "n_ants",
        "max_iterations",
        "min_iterations",
        "alpha",
        "beta",
        "rho",
        "tau_min",
        "tau_max",
        "elite_weight",
        "k_min",
        "kmin",
        "k_max",
        "kmax",
        "max_age_best_model",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_sa_keys: HashSet<&str> = [
        "initial_temperature",
        "cooling_rate",
        "min_temperature",
        "max_iterations",
        "snapshot_interval",
        "k_min",
        "kmin",
        "k_max",
        "kmax",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_ils_keys: HashSet<&str> = [
        "max_iterations",
        "perturbation_size",
        "local_search_steps",
        "max_no_improve",
        "snapshot_interval",
        "k_min",
        "kmin",
        "k_max",
        "kmax",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_lasso_keys: HashSet<&str> = [
        "alpha_min",
        "alpha_max",
        "n_alphas",
        "max_iter",
        "tolerance",
        "l1_ratio",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_gpu_keys: HashSet<&str> = [
        "memory_policy",
        "max_total_memory_mb",
        "max_buffer_size_mb",
        "fallback_to_cpu",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_importance_keys: HashSet<&str> = [
        "compute_importance",
        "n_permutations_mda",
        "scaled_importance",
        "importance_aggregation",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_experimental_keys: HashSet<&str> = [].iter().cloned().collect();

    let valid_sections: HashSet<&str> = [
        "general",
        "data",
        "cv",
        "voting",
        "multiclass",
        "ga",
        "beam",
        "mcmc",
        "aco",
        "sa",
        "lasso",
        "ils",
        "gpu",
        "importance",
        "experimental",
    ]
    .iter()
    .cloned()
    .collect();

    let valid_multiclass_keys: HashSet<&str> = ["strategy", "aggregation", "sharing"]
        .iter()
        .cloned()
        .collect();

    let mut unknown_params = Vec::new();

    // Check top-level sections
    if let Some(mapping) = yaml_value.as_mapping() {
        for (key, value) in mapping {
            if let Some(section_name) = key.as_str() {
                if !valid_sections.contains(section_name) {
                    unknown_params.push(format!("Unknown section: '{}'", section_name));
                    continue;
                }

                // Check keys within each section
                if let Some(section_mapping) = value.as_mapping() {
                    let valid_keys = match section_name {
                        "general" => &valid_general_keys,
                        "data" => &valid_data_keys,
                        "cv" => &valid_cv_keys,
                        "voting" => &valid_voting_keys,
                        "multiclass" => &valid_multiclass_keys,
                        "ga" => &valid_ga_keys,
                        "beam" => &valid_beam_keys,
                        "mcmc" => &valid_mcmc_keys,
                        "aco" => &valid_aco_keys,
                        "sa" => &valid_sa_keys,
                        "ils" => &valid_ils_keys,
                        "lasso" => &valid_lasso_keys,
                        "gpu" => &valid_gpu_keys,
                        "importance" => &valid_importance_keys,
                        "experimental" => &valid_experimental_keys,
                        _ => continue,
                    };

                    for param_key in section_mapping.keys() {
                        if let Some(param_name) = param_key.as_str() {
                            if !valid_keys.contains(param_name) {
                                unknown_params.push(format!(
                                    "'{}' in section '{}'",
                                    param_name, section_name
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    if !unknown_params.is_empty() {
        let error_msg = format!(
            "Unknown parameter: {}. These parameters will be ignored. Please check for typos or remove them.",
            unknown_params.join("; ")
        );
        return Err(error_msg);
    }

    Ok(())
}

/// Loads and validates parameters from a YAML file.
///
/// # Arguments
///
/// * `param_file` - Path to the YAML parameter file.
///
/// # Returns
///
/// * `Result<Param, Box<dyn Error>>` - Loaded and validated parameters or an error.
///
/// # Errors
///
/// * Returns an error if the file cannot be read or if validation fails.
///
/// # Examples
/// ```no_run
/// # use gpredomics::param::get;
/// # let params = get("samples/tests/param.yaml".to_string())?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn get(param_file: String) -> Result<Param, Box<dyn Error>> {
    // Read the file content as a string
    let yaml_content = std::fs::read_to_string(&param_file)?;

    // First, parse as generic YAML to check for unknown parameters
    let yaml_value: serde_yaml::Value = serde_yaml::from_str(&yaml_content)?;

    // Check for unknown parameters
    if let Err(e) = check_unknown_params(&yaml_value) {
        return Err(e.into());
    }

    // Now deserialize into the Param struct from the same content
    let mut config: Param = serde_yaml::from_str(&yaml_content)?;

    let _ = validate(&mut config)?;

    Ok(config)
}

/// Validates the provided parameters and issues warnings for potential misconfigurations.
///
/// # Arguments
///
/// * `param` - Mutable reference to the Param struct to be validated.
///
/// # Returns
///
/// * `Result<(), String>` - Ok if validation passes, Err with a message if validation fails.
///
/// # Warnings
///
/// * Issues warnings for specific parameter combinations that may lead to suboptimal performance or data leakage.
///
/// # Examples
/// ```
/// # use gpredomics::param::{Param, validate};
/// let mut params = Param::default();
/// validate(&mut params)?;
/// # Ok::<(), String>(())
/// ```
pub fn validate(param: &mut Param) -> Result<(), String> {
    if param.general.log_base.len() > 0 {
        param.general.display_colorful = false;
    }

    if param.cv.fit_on_valid && param.data.Xtest == "".to_string() {
        warn!("fit_on_valid=true without independent test set risks data leakage!");
    }

    if param.general.gpu {
        warn!(
            "GPU acceleration enabled: computations use f32 precision for performance.\n  \
            CPU uses f64 precision. Minor numerical differences (order of 1e-7) are expected\n  \
            between CPU and GPU runs, which may lead to slightly different model rankings\n  \
            and final results. For perfect reproducibility, use the same backend (CPU or GPU)\n  \
            across all runs."
        );
    }

    if param.general.algo == "beam" && !param.general.keep_trace {
        warn!("keep_trace is deactivated: only the last models will be kept in memory during BEAM runs. \
        If you want to get the best models across all k size, please enable keep_trace.");
    }

    let uses_or_language = param.general.language.split(',').any(|l| {
        let l = l.trim().to_lowercase();
        l.ends_with("-or") || l.ends_with("_or")
    });
    if uses_or_language && param.general.algo != "beam" {
        return Err(format!(
            "OR languages (binary-or, ternary-or, ratio-or) are only supported by the beam algorithm, \
             but general.algo is '{}'",
            param.general.algo
        ));
    }

    if param.general.threshold_ci_alpha > 0.0 && param.general.threshold_ci_alpha < 1.0 {
        validate_bootstrap(param)?
    };

    if (param.data.Xtest.is_empty() && !param.data.ytest.is_empty())
        || (!param.data.Xtest.is_empty() && param.data.ytest.is_empty())
    {
        return Err(format!("Both Xtest and ytest must be provided together.",));
    }

    // Validate k_min and k_max constraints
    if param.ga.k_min > 0 && param.ga.k_max > 0 && param.ga.k_min > param.ga.k_max {
        return Err(format!(
            "Invalid k_min={} and k_max={}: k_min must be less than or equal to k_max when both are > 0.",
            param.ga.k_min, param.ga.k_max
        ));
    }

    validate_task(param)?;
    validate_penalties(param)?;
    Ok(())
}

/// Checks that an explicit `general.task` agrees with `general.fit`.
pub fn validate_task(param: &Param) -> Result<(), String> {
    let fit = &param.general.fit;
    match param.general.task {
        None => Ok(()),
        Some(TaskType::regression) if !fit.is_regression() => Err(format!(
            "task=regression requires a regression fit (spearman, pearson, rmse, mutual_information), got fit={:?}.",
            fit
        )),
        // mutual_information is defined for discrete targets too, so it stays allowed.
        Some(TaskType::binary | TaskType::multiclass)
            if fit.is_regression() && *fit != FitFunction::mutual_information =>
        {
            Err(format!(
                "task={:?} is a classification task and cannot use the regression fit {:?}.",
                param.general.task_type(),
                fit
            ))
        }
        Some(_) => Ok(()),
    }
}

fn validate_bootstrap(param: &mut Param) -> Result<(), String> {
    if param.general.threshold_ci_n_bootstrap == 0 {
        return Ok(());
    }

    if param.general.threshold_ci_alpha <= 0.0 || param.general.threshold_ci_alpha >= 1.0 {
        return Err(format!(
            "Invalid threshold_ci_alpha={:.3}. Must be in range (0, 1).",
            param.general.threshold_ci_alpha
        ));
    }

    if param.general.threshold_ci_frac_bootstrap <= 0.0
        || param.general.threshold_ci_frac_bootstrap > 1.0
    {
        return Err(format!(
            "Invalid threshold_ci_frac_bootstrap={:.3}. Must be in range (0, 1).",
            param.general.threshold_ci_frac_bootstrap
        ));
    }

    const B_MIN: usize = 1000; // CI (Efron & Tibshirani 1993)
    const B_REC: usize = 2000; // Robustness (Rousselet et al. 2021)

    let B = param.general.threshold_ci_n_bootstrap;

    if B < B_MIN {
        warn!(
            "Bootstrap B={} < {} (Efron & Tibshirani 1993 minimum for percentile CI). \
                Quantile estimates may be unstable. Increase B or disable (set to 0).",
            B, B_MIN
        );
    } else if B < B_REC {
        warn!(
            "Bootstrap B={} < {} (Rousselet et al. 2021 recommendation). \
                Percentile CI may be too narrow for small samples. \
                Consider B ≥ {} for {}% CI stability.",
            B,
            B_REC,
            B_REC,
            (1.0 - param.general.threshold_ci_alpha) * 100.0
        );
    }

    Ok(())
}

fn validate_penalties(param: &mut Param) -> Result<(), String> {
    if param.general.k_penalty < 0.0 {
        return Err(format!(
            "Invalid k_penalty={:.3}. Must be >= 0.",
            param.general.k_penalty
        ));
    }

    if param.general.fr_penalty < 0.0 {
        return Err(format!(
            "Invalid fr_penalty={:.3}. Must be >= 0.",
            param.general.fr_penalty
        ));
    }

    if param.general.bias_penalty < 0.0 {
        return Err(format!(
            "Invalid bias_penalty={:.3}. Must be >= 0.",
            param.general.bias_penalty
        ));
    }

    if param.general.threshold_ci_penalty < 0.0 {
        return Err(format!(
            "Invalid threshold_ci_penalty={:.3}. Must be >= 0.",
            param.general.threshold_ci_penalty
        ));
    }

    if param.general.algo == "ga".to_string()
        && param.ga.random_sampling_pct > 0.0
        && param.cv.overfit_penalty > 0.0
    {
        return Err(format!("Randomized samples and overfit penalty cannot be used together. If you want to resample the folds of the cross-validation used to penalise overfitting, you can use the parameter random_sampling_epochs."));
    }

    Ok(())
}

/// Default value definitions
fn seed_default() -> u64 {
    4815162342
}
fn empty_string() -> String {
    "".to_string()
}
fn min_epochs_default() -> usize {
    10
}
fn max_epochs_default() -> usize {
    200
}
fn max_age_best_model_default() -> usize {
    10
}
fn algorithm_default() -> String {
    "ga".to_string()
}
fn feature_selection_method_default() -> PreselectionMethod {
    PreselectionMethod::wilcoxon
}
fn feature_minimal_prevalence_pct_default() -> f64 {
    10.0
}
fn feature_maximal_adj_pvalue_default() -> f64 {
    0.5
}
fn feature_minimal_log_abs_bayes_factor_default() -> f64 {
    2.0
}
fn language_default() -> String {
    "binary".to_string()
}
fn data_type_default() -> String {
    "raw".to_string()
}
fn data_type_epsilon_default() -> f64 {
    1e-5
}
fn feature_keep_trace_default() -> bool {
    true
}
fn save_experiment_default() -> String {
    "".to_string()
}
fn log_base_default() -> String {
    "".to_string()
}
fn log_suffix_default() -> String {
    "log".to_string()
}
fn log_level_default() -> String {
    "info".to_string()
}
fn folds_default() -> usize {
    5
}
fn n_permutations_mda_default() -> usize {
    100
}
fn importance_aggregation_default() -> ImportanceAggregation {
    ImportanceAggregation::mean
}
fn aco_n_ants_default() -> usize {
    100
}
fn aco_max_iterations_default() -> usize {
    200
}
fn aco_beta_default() -> f64 {
    2.0
}
fn aco_rho_default() -> f64 {
    0.1
}
fn aco_tau_min_default() -> f64 {
    0.01
}
fn aco_elite_weight_default() -> f64 {
    2.0
}
fn ten_default() -> usize {
    10
}
fn one_f64_default() -> f64 {
    1.0
}
fn sa_cooling_rate_default() -> f64 {
    0.995
}
fn sa_min_temp_default() -> f64 {
    0.001
}
fn sa_max_iterations_default() -> usize {
    10000
}
fn sa_snapshot_interval_default() -> usize {
    100
}
fn lasso_alpha_min_default() -> f64 {
    0.001
}
fn lasso_n_alphas_default() -> usize {
    100
}
fn lasso_max_iter_default() -> usize {
    1000
}
fn lasso_tol_default() -> f64 {
    1e-4
}
fn ils_max_iterations_default() -> usize {
    100
}
fn ils_perturbation_size_default() -> usize {
    3
}
fn ils_local_search_steps_default() -> usize {
    50
}
fn ils_max_no_improve_default() -> usize {
    20
}
fn specialist_threshold_default() -> f64 {
    0.7
}
fn fit_default() -> FitFunction {
    FitFunction::auc
}
fn n_model_to_display_default() -> u32 {
    10
}
fn false_default() -> bool {
    false
}
fn true_default() -> bool {
    true
}
fn beam_method_default() -> BeamMethod {
    BeamMethod::LimitedExhaustive
}
fn best_models_ci_alpha_default() -> f64 {
    0.05
}
fn fbm_ci_method_default() -> FbmCIMethod {
    FbmCIMethod::wilson
}
fn max_nb_of_models_default() -> usize {
    10000
}
fn max_clause_size_default() -> usize {
    3
}
fn class_names_default() -> Vec<String> {
    Vec::new()
}
fn memory_policy_default() -> GpuMemoryPolicy {
    GpuMemoryPolicy::Adaptive
}
fn max_total_memory_mb_default() -> u64 {
    256
}
fn max_buffer_size_mb_default() -> u32 {
    128
}
fn fallback_to_cpu_default() -> bool {
    true
}
fn n_iter_default() -> usize {
    1_000
}
fn n_burn_default() -> usize {
    500
}
fn lambda_default() -> f64 {
    0.001
}
fn nmin_default() -> u32 {
    10
}
fn zero_default() -> f64 {
    0.0
}
fn uzero_default() -> usize {
    0
}
fn half_default() -> f64 {
    0.5
}
fn one_default() -> usize {
    1
}
fn threshold_ci_penalty_default() -> f64 {
    0.5
}
fn threshold_ci_alpha_default() -> f64 {
    0.05
}
fn threshold_ci_frac_default() -> f64 {
    1.0
}
fn voting_default() -> VotingMethod {
    VotingMethod::Majority
}
fn diversity_voting_default() -> f64 {
    5.0
}
fn k_max_default() -> usize {
    200
}
fn pop_size_default() -> u32 {
    5000
}
fn ga_elite_pct_default() -> f64 {
    2.0
}
fn ga_random_pct_default() -> f64 {
    2.0
}
fn ga_mut_children_pct_default() -> f64 {
    80.0
}
fn ga_mut_features_pct_default() -> f64 {
    20.0
}
fn ga_mut_non_null_pct_default() -> f64 {
    20.0
}
fn holdout_ratio_default() -> f64 {
    0.2
}
fn best_models_criterion_default() -> f64 {
    10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_unknown_params_valid() {
        let yaml = r#"
            general:
                seed: 42
                algo: ga
            data:
                X: "test.tsv"
                y: "test.tsv"
            "#;
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        assert!(check_unknown_params(&value).is_ok());
    }

    #[test]
    fn test_check_unknown_params_invalid_section() {
        let yaml = r#"
            general:
                seed: 42
            unknown_section:
                param: 123
            "#;
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        let result = check_unknown_params(&value);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("unknown_section"));
    }

    #[test]
    fn test_check_unknown_params_invalid_parameter() {
        let yaml = r#"
            general:
                seed: 42
                wrong_param: 999
            data:
                X: "test.tsv"
            "#;
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        let result = check_unknown_params(&value);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("wrong_param"));
    }

    #[test]
    fn test_check_unknown_params_typo() {
        let yaml = r#"
            ga:
                populaton_size: 5000
            "#;
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        let result = check_unknown_params(&value);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("populaton_size"));
    }

    #[test]
    fn test_check_unknown_params_alias_accepted() {
        let yaml = r#"
            ga:
                kmin: 1
                kmax: 200
            beam:
                kmin: 1
                kmax: 200
            "#;
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        assert!(check_unknown_params(&value).is_ok());
    }

    #[test]
    fn test_validate_or_languages_require_beam() {
        let mut param = Param::default();
        param.general.algo = "ga".to_string();
        param.general.language = "bin,ter-or".to_string();
        let err = validate(&mut param).unwrap_err();
        assert!(err.contains("beam"), "{}", err);

        param.general.algo = "beam".to_string();
        assert!(validate(&mut param).is_ok());
        assert_eq!(param.beam.max_clause_size, 3);
    }

    #[test]
    fn test_validate_k_min_k_max_valid() {
        let mut param = Param::default();
        param.ga.k_min = 1;
        param.ga.k_max = 10;
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_k_min_k_max_equal() {
        let mut param = Param::default();
        param.ga.k_min = 5;
        param.ga.k_max = 5;
        // k_min = k_max is now allowed to force exactly k features
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_k_min_greater_than_k_max() {
        let mut param = Param::default();
        param.ga.k_min = 10;
        param.ga.k_max = 5;
        let result = validate(&mut param);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .contains("k_min must be less than or equal to k_max"));
    }

    #[test]
    fn test_validate_k_min_zero_allowed() {
        let mut param = Param::default();
        param.ga.k_min = 0;
        param.ga.k_max = 10;
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_k_max_zero_allowed() {
        let mut param = Param::default();
        param.ga.k_min = 5;
        param.ga.k_max = 0;
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_both_k_zero_allowed() {
        let mut param = Param::default();
        param.ga.k_min = 0;
        param.ga.k_max = 0;
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_task_inferred_from_fit_when_absent() {
        let mut param = Param::default();
        assert_eq!(param.general.task, None);
        assert_eq!(param.general.task_type(), TaskType::binary);
        assert!(!param.general.is_regression());

        for fit in [
            FitFunction::spearman,
            FitFunction::pearson,
            FitFunction::rmse,
            FitFunction::mutual_information,
        ] {
            param.general.fit = fit;
            assert_eq!(param.general.task_type(), TaskType::regression);
            assert!(param.general.is_regression());
            assert!(validate(&mut param).is_ok());
        }
    }

    #[test]
    fn test_explicit_task_overrides_inference() {
        let mut param = Param::default();
        param.general.fit = FitFunction::mutual_information;
        param.general.task = Some(TaskType::binary);
        assert_eq!(param.general.task_type(), TaskType::binary);
        assert!(!param.general.is_regression());
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_task_rejects_mismatched_fit() {
        let mut param = Param::default();
        param.general.task = Some(TaskType::regression);
        param.general.fit = FitFunction::auc;
        assert!(validate(&mut param).is_err());

        param.general.task = Some(TaskType::binary);
        param.general.fit = FitFunction::rmse;
        assert!(validate(&mut param).is_err());

        param.general.task = Some(TaskType::regression);
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_validate_task_multiclass() {
        let mut param = Param::default();
        param.general.task = Some(TaskType::multiclass);
        assert!(param.general.is_multiclass());
        assert!(validate(&mut param).is_ok());
        assert_eq!(param.multiclass.strategy, MulticlassStrategy::ovo);
        assert_eq!(
            param.multiclass.aggregation,
            MulticlassAggregation::vote_tie_break
        );

        // cross-validation wraps the whole multiclass procedure
        param.general.cv = true;
        assert!(validate(&mut param).is_ok());
    }

    #[test]
    fn test_multiclass_section_parses_from_yaml() {
        let yaml = "general:\n  task: multiclass\nmulticlass:\n  strategy: ova\n  aggregation: maximization\n";
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        assert!(check_unknown_params(&value).is_ok());
        let param: Param = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(param.multiclass.strategy, MulticlassStrategy::ova);
        assert_eq!(
            param.multiclass.aggregation,
            MulticlassAggregation::maximization
        );
    }

    #[test]
    fn test_task_key_parses_from_yaml() {
        let yaml = "general:\n  task: regression\n  fit: spearman\n";
        let value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        assert!(check_unknown_params(&value).is_ok());
        let param: Param = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(param.general.task, Some(TaskType::regression));
    }
}

fn mcmc_method_default() -> String {
    "gibbs".to_string()
}
fn mcmc_p0_default() -> f64 {
    0.1
}
fn mcmc_n_chains_default() -> usize {
    1
}
