use crate::cinfo;
use crate::cv::CV;
use crate::data::Data;
use crate::gpu::GpuAssay;
use crate::individual::data_type;
use crate::individual::language;
use crate::individual::Individual;
use crate::individual::ThresholdCI;
use crate::individual::BINARY_LANG;
use crate::individual::BINARY_OR_LANG;
use crate::individual::POW2_LANG;
use crate::individual::RATIO_LANG;
use crate::individual::RAW_TYPE;
use crate::individual::TERNARY_LANG;
use crate::individual::{base_language, is_or_language, or_language};
use crate::param::Param;
use crate::population::Population;
use crate::utils::{display_epoch, display_epoch_legend};
use log::{debug, error, info, warn};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

//-----------------------------------------------------------------------------
// Mathematical utilities
//-----------------------------------------------------------------------------

/// Generates all unique combinations of `k` features from the given feature set.
///
/// # Arguments
///
/// * `features` - A vector of feature indices to choose from.
/// * `k` - The number of features to include in each combination.
///
/// # Returns
///
/// A vector of vectors, where each inner vector represents a unique combination of `k` features.
///
/// # Example
///
/// ```ignore
/// # use gpredomics::beam::generate_combinations;
/// # use std::vec;
/// let features = vec![0, 1, 2];
/// let combinations = generate_combinations(&features, 2);
/// assert_eq!(combinations, vec![vec![0, 1], vec![0, 2], vec![1, 2]]);
/// ```
fn generate_combinations(features: &Vec<usize>, k: usize) -> Vec<Vec<usize>> {
    let mut combinations = HashSet::new();
    let mut indices = (0..k).collect::<Vec<_>>();

    if k > features.len() || k == 0 {
        return vec![];
    }

    loop {
        let combination: Vec<usize> = indices.iter().map(|&i| features[i]).collect();
        combinations.insert(combination);

        let mut i = k as isize - 1;
        while i >= 0 && indices[i as usize] == features.len() - k + i as usize {
            i -= 1;
        }

        if i < 0 {
            break;
        }

        indices[i as usize] += 1;
        for j in i + 1..k as isize {
            indices[j as usize] = indices[(j - 1) as usize] + 1;
        }
    }

    let mut result: Vec<Vec<usize>> = combinations.into_iter().collect();
    result.sort();
    result
}

/// Combines best feature combinations with single features to generate new unique combinations.
///
/// # Arguments
///
/// * `best_combinations` - A vector of vectors, where each inner vector represents a best combination of features.
/// * `features` - A vector of feature indices to combine with the best combinations.
///
/// # Returns
///
/// A vector of vectors, where each inner vector represents a unique combination of features formed by adding one feature from `features` to each best combination.
///
/// # Example
///
/// ```ignore
/// # use gpredomics::beam::combine_with_best;
/// # use std::vec;
/// let best_combinations = vec![vec![0, 1], vec![1, 2]];
/// let features = vec![2, 3];
/// let new_combinations = combine_with_best(best_combinations, &features);
/// assert_eq!(new_combinations, vec![vec![0, 1, 2], vec![0, 1, 3], vec![1, 2, 3]]);
/// ```
fn combine_with_best(best_combinations: Vec<Vec<usize>>, features: &Vec<usize>) -> Vec<Vec<usize>> {
    let single_feature_combinations = generate_combinations(features, 1);

    let all_combinations: Vec<Vec<usize>> = best_combinations
        .into_par_iter()
        .flat_map(|best_combination| {
            single_feature_combinations
                .iter()
                .filter_map(|single_feature| {
                    let feature = single_feature[0];
                    if !best_combination.contains(&feature) {
                        let mut combined_vec = best_combination.clone();
                        combined_vec.push(feature);
                        combined_vec.sort();
                        Some(combined_vec)
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let unique_combinations: HashSet<Vec<usize>> = all_combinations.into_iter().collect();
    let mut result: Vec<Vec<usize>> = unique_combinations.into_iter().collect();
    result.sort();
    result
}

/// Computes the binomial coefficient C(n, k) = n! / (k! * (n - k)!).
///
/// # Arguments
///
/// * `n` - The total number of items.
/// * `k` - The number of items to choose.
///
/// # Panics
///
/// This function will panic if an arithmetic overflow occurs during the calculation.
///
/// # Returns
///
/// The binomial coefficient C(n, k).
///
/// # Example
///
/// ```ignore
/// # use gpredomics::beam::binomial_coefficient;
/// let coeff = binomial_coefficient(5, 2);
/// assert_eq!(coeff, 10);
/// ```
fn binomial_coefficient(n: u128, k: u128) -> u128 {
    if k > n {
        return 0;
    }
    let k = if k > n / 2 { n - k } else { k };

    let mut result = 1u128;
    for i in 0..k {
        let numerator = n - i;
        let denominator = i + 1;

        if let Some(new_result) = result.checked_mul(numerator) {
            result = new_result / denominator;
        } else {
            error!("Error: Arithmetic overflow in binomial coefficient calculation (there are more than 2e128-1 possible combinations !) \
                \nSuggestions: Reduce k_max, make the preselection criteria for features considerably stricter, or even better, set a max_nb_of_models");
            panic!();
        }
    }
    result
}

/// Finds the maximum `n` such that C(n, k) <= target.
///
/// # Arguments
///
/// * `k` - The number of items to choose.
/// * `target` - The target value for the binomial coefficient.
///
/// # Returns
///
/// The maximum `n` such that C(n, k) <= target.
fn max_n_for_combinations(k: u128, target: u128) -> u128 {
    let mut n = k;
    loop {
        let combinations = binomial_coefficient(n, k);
        if combinations > target {
            break;
        }
        n += 1;
    }
    n - 1
}

//-----------------------------------------------------------------------------
// Individual & Population utilities
//-----------------------------------------------------------------------------

/// Generates a population of individuals from given feature combinations.
///
/// # Arguments
///
/// * `features_combination` - A vector of vectors, where each inner vector represents a combination of feature indices.
/// * `pattern_ind` - An individual pattern to base the new individuals on.
/// * `expected_k` - The expected number of features for each individual.
/// * `param` - Parameters for individual generation.
///
/// # Returns
///
/// A population of individuals generated from the feature combinations.
///
/// # Notes
///
/// The function handles language-specific constraints for TERNARY and RATIO languages by removing or converting invalid models:
/// * At k == 1: it converts TERNARY models to BINARY (ternary with only positive features) and keep TERNARY with only negative features to preserve diversity for k=2.
/// * At k == 1: it converts RATIO models to BINARY (ratio with only positive features) or TERNARY (ratio with only negative features) to preserve mathematical consistency and diversity for k=2.
/// * At k > 1: it converts TERNARY models with only positive features to BINARY if respects language constraints.
/// * At k > 1: it rejects TERNARY models that do not have negative features to align with TERNARY definition.
/// * This rejection is temporary and has to be refined in future versions, when AUC will be able to be computed in both directions.
/// * At k > 1: it rejects RATIO models that do not have both positive and negative features.
///
/// # Example
///
/// ```ignore
/// # use gpredomics::beam::pop_from_combinations;
/// # use gpredomics::individual::Individual;
/// # use gpredomics::param::Param;
/// # use std::vec;
/// let features_combination = vec![vec![0, 1], vec![1, 2]];
/// let pattern_ind = Individual::new(); // Assume a valid Individual instance
/// let param = Param::default(); // Assume a valid Param instance
/// let population = pop_from_combinations(features_combination, pattern_ind, 2, &param);
/// assert_eq!(population.individuals.len(), 2);
/// ```
fn pop_from_combinations(
    features_combination: Vec<Vec<usize>>,
    pattern_ind: Individual,
    expected_k: usize,
    param: &Param,
) -> Population {
    let languages: Vec<u8> = param
        .general
        .language
        .split(",")
        .map(language)
        .filter(|x| *x != POW2_LANG)
        .collect();
    let data_types: Vec<u8> = param.general.data_type.split(",").map(data_type).collect();

    // The pattern's own features are replaced for every candidate, so candidates
    // start from a copy that carries none of them.
    let mut shell = pattern_ind.clone();
    shell.features.clear();

    // Candidates of one combination are independent of the others: they are built
    // in parallel and gathered in combination order, so the population is the
    // same whatever the number of threads.
    let per_combination: Vec<(Vec<Individual>, usize, usize)> = features_combination
        .par_iter()
        .map(|combination| {
            let mut ter_converted_count = 0;
            let mut ratio_converted_count = 0;
            let mut ind_vec: Vec<Individual> = vec![];
            for language in &languages {
                for data_type in &data_types {
                    // OR languages follow the rules of their base language, then store singleton clauses
                    let is_or = is_or_language(*language);
                    let mut base = base_language(*language);
                    let binary_requested =
                        languages.contains(&if is_or { BINARY_OR_LANG } else { BINARY_LANG });

                    let mut tmp_ind = shell.clone();

                    tmp_ind.data_type = *data_type;
                    tmp_ind.features = combination
                        .iter()
                        .filter_map(|&k| pattern_ind.features.get(&k).map(|&coeff| (k, coeff)))
                        .filter(|(_, coeff)| *coeff != 0)
                        .collect();

                    // Check feature signs for validation (only for k > 1)
                    let mut skip_model = false;
                    if expected_k > 1 {
                        let has_negative = tmp_ind.features.values().any(|&coef| coef < 0);
                        let has_positive = tmp_ind.features.values().any(|&coef| coef > 0);

                        if base == TERNARY_LANG {
                            if !has_negative && has_positive {
                                // TERNARY with only positive features → convert to BINARY
                                tmp_ind.features.retain(|_, &mut coeff| coeff > 0);
                                if !binary_requested {
                                    ter_converted_count += 1;
                                }
                                base = BINARY_LANG;
                            } else if !has_positive {
                                // TERNARY with only negative features → reject (not equivalent to BINARY)
                                skip_model = true;
                            }
                        } else if base == RATIO_LANG {
                            // RATIO requires BOTH positive AND negative features
                            if !has_positive || !has_negative {
                                skip_model = true;
                            }
                        }
                    } else if expected_k == 1 {
                        // For k==1, converts ratio to ternary/binary to keep mathematical consistency
                        if base == RATIO_LANG {
                            ratio_converted_count += 1;
                            if tmp_ind.features.values().all(|&coef| coef > 0) {
                                base = BINARY_LANG;
                            } else if tmp_ind.features.values().all(|&coef| coef < 0) {
                                base = TERNARY_LANG;
                            }
                        } else if base == TERNARY_LANG {
                            // For k==1, converts ternary to binary (only positive features)
                            if tmp_ind.features.values().all(|&coef| coef > 0) {
                                if !binary_requested {
                                    ter_converted_count += 1;
                                }
                                base = BINARY_LANG;
                            }
                        }
                    }

                    // Remove -1 for Binary Individual
                    if base == BINARY_LANG {
                        tmp_ind.features = tmp_ind
                            .features
                            .into_iter()
                            .filter(|(_, coeff)| *coeff > 0)
                            .collect();
                    }

                    tmp_ind.language = if is_or { or_language(base) } else { base };
                    tmp_ind.k = tmp_ind.features.len();
                    if is_or {
                        tmp_ind.set_singleton_clauses();
                    } else {
                        tmp_ind.clauses = None;
                    }

                    // Add individual if valid and has expected number of features
                    if !skip_model && tmp_ind.k == expected_k {
                        ind_vec.push(tmp_ind);
                    }
                }
            }
            (ind_vec, ter_converted_count, ratio_converted_count)
        })
        .collect();

    let mut ter_converted_count = 0;
    let mut ratio_converted_count = 0;
    let mut ind_vec: Vec<Individual> = Vec::new();
    for (individuals, ter, ratio) in per_combination {
        ter_converted_count += ter;
        ratio_converted_count += ratio;
        ind_vec.extend(individuals);
    }

    if ter_converted_count > 0 {
        info!(
            "Converted {} TERNARY models with only positive features to BINARY to respect language constraints.",
            ter_converted_count
        )
    }

    if ratio_converted_count > 0 {
        warn!(
            "Converted {} RATIO models at k=1 to BINARY (positive-only) or TERNARY (negative-only) to keep diversity for next iteration. \
            Consider set k_start >=2 if you prefer to start from real RATIO models.",
            ratio_converted_count
        )
    }

    let mut pop = Population {
        individuals: ind_vec,
    };
    pop.compute_hash();

    pop
}

// fn count_feature_appearances(population: &Population) -> HashMap<usize, usize> {
//     let mut feature_counts = HashMap::new();

//     for individual in &population.individuals {
//         for feature in individual.features.keys() {
//             *feature_counts.entry(*feature).or_insert(0) += 1;
//         }
//     }

//     feature_counts
// }

// fn get_important_features(feature_counts: HashMap<usize, usize>, nb_features_to_keep: usize) -> Vec<usize> {
//     let mut important_features: Vec<_> = feature_counts.into_iter().collect();
//     important_features.sort_by(|a, b| b.1.cmp(&a.1));
//     important_features.into_iter().take(nb_features_to_keep).map(|(feature, _)| feature).collect()
// }

/// Selects features from the best population by collecting all unique features present.
///
/// # Arguments
///
/// * `best_pop` - Population of best models (sorted by fit).
///
/// # Returns
///
/// A vector of unique feature indices present in the best population.
fn select_features_from_best(best_pop: &Population) -> Vec<usize> {
    let mut unique_features = HashSet::new();
    let mut features: Vec<usize> = vec![];

    for individual in &best_pop.individuals {
        for best_feature in individual.features.keys() {
            unique_features.insert(*best_feature);
        }
    }

    debug!("Features kept: {:?}", unique_features.len());

    features.extend(unique_features.into_iter());

    features
}

/// Selects features based on their frequency in the best models
///
/// Features are selected if they appear in at least `min_freq_pct`% of the best models,
/// OR if they appear in any of the top `top_models_pct`% of the best models.
///
/// # Arguments
///
/// * `best_pop` - Population of best models (sorted by fit)
/// * `min_freq_pct` - Minimum frequency percentage for a feature to be kept (e.g., 10.0 for 10%)
/// * `top_models_pct` - Percentage of top models whose features are all kept (e.g., 10.0 for top 10%)
///
/// # Returns
///
/// A vector of selected feature indices.
///
/// # Notes
///
/// This method is the same as the one implemented in Predomics terbeam.
fn select_features_from_best_with_frequency(
    best_pop: &Population,
    min_freq_pct: f64,
    top_models_pct: f64,
) -> Vec<usize> {
    if best_pop.individuals.is_empty() {
        return vec![];
    }

    let total_models = best_pop.individuals.len();
    let min_freq_count = (total_models as f64 * min_freq_pct / 100.0).ceil() as usize;
    let top_models_count = ((total_models as f64 * top_models_pct / 100.0)
        .ceil()
        .max(1.0)) as usize;

    // Count feature occurrences across all best models
    let mut feature_counts: HashMap<usize, usize> = HashMap::new();
    for individual in &best_pop.individuals {
        for &feature_idx in individual.features.keys() {
            *feature_counts.entry(feature_idx).or_insert(0) += 1;
        }
    }

    // Collect features from top models
    let mut top_features = HashSet::new();
    for individual in best_pop.individuals.iter().take(top_models_count) {
        for &feature_idx in individual.features.keys() {
            top_features.insert(feature_idx);
        }
    }

    // Select features: either frequent enough OR in top models
    let mut selected_features = HashSet::new();
    for (&feature_idx, &count) in &feature_counts {
        if count >= min_freq_count || top_features.contains(&feature_idx) {
            selected_features.insert(feature_idx);
        }
    }

    let features: Vec<usize> = selected_features.into_iter().collect();

    debug!(
        "Features kept: {} (min_freq: {}/{} models, top {}% = {} models, {} features from top models)",
        features.len(),
        min_freq_count,
        total_models,
        top_models_pct,
        top_models_count,
        top_features.len()
    );

    features
}

/// Select features for RATIO language with balanced positive/negative selection (R-like approach)
///
/// This function replicates the R getFeatures2Keep() logic:
/// 1. Separates features by sign (positive vs negative coefficients)
/// 2. For each sign, applies three cumulative criteria (OR logic):
///    - Feature appears in at least 1 model of veryBest (top top_models_pct%)
///    - Feature frequency > threshold (min_freq_pct%)
///    - Feature is in the top nb_best/2 for that sign
/// 3. Guarantees at least 50% of top features from each sign are kept
///
/// # Arguments
///
/// * `best_pop` - Population of best models (sorted by fit)
/// * `min_freq_pct` - Minimum frequency percentage threshold (default 1.0 in R)
/// * `top_models_pct` - Percentage defining "veryBest" models (default 10.0)
/// * `nb_best` - Number of best features per sign to consider (typically best_pop.len())
///
/// # Returns
///
/// A vector of selected feature indices.
fn select_features_for_ratio(
    best_pop: &Population,
    min_freq_pct: f64,
    top_models_pct: f64,
    nb_best: usize,
) -> Vec<usize> {
    if best_pop.individuals.is_empty() {
        return vec![];
    }

    let total_models = best_pop.individuals.len();
    let min_freq_count = (total_models as f64 * min_freq_pct / 100.0).ceil().max(1.0) as usize;
    let top_models_count = ((total_models as f64 * top_models_pct / 100.0)
        .ceil()
        .max(1.0)) as usize;
    let half_nb_best = (nb_best / 2).max(1);

    // Separate feature counts by sign
    let mut positive_counts: HashMap<usize, usize> = HashMap::new();
    let mut negative_counts: HashMap<usize, usize> = HashMap::new();

    for individual in &best_pop.individuals {
        for (&feature_idx, &coeff) in &individual.features {
            if coeff > 0 {
                *positive_counts.entry(feature_idx).or_insert(0) += 1;
            } else if coeff < 0 {
                *negative_counts.entry(feature_idx).or_insert(0) += 1;
            }
        }
    }

    // Collect features from veryBest (top models)
    let mut very_best_positive = HashSet::new();
    let mut very_best_negative = HashSet::new();

    for individual in best_pop.individuals.iter().take(top_models_count) {
        for (&feature_idx, &coeff) in &individual.features {
            if coeff > 0 {
                very_best_positive.insert(feature_idx);
            } else if coeff < 0 {
                very_best_negative.insert(feature_idx);
            }
        }
    }

    // Sort features by frequency for each sign
    let mut sorted_positive: Vec<(usize, usize)> = positive_counts
        .iter()
        .map(|(&idx, &count)| (idx, count))
        .collect();
    sorted_positive.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut sorted_negative: Vec<(usize, usize)> = negative_counts
        .iter()
        .map(|(&idx, &count)| (idx, count))
        .collect();
    sorted_negative.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    // Get top half_nb_best features for each sign
    let top_positive_features: HashSet<usize> = sorted_positive
        .iter()
        .take(half_nb_best)
        .map(|(idx, _)| *idx)
        .collect();

    let top_negative_features: HashSet<usize> = sorted_negative
        .iter()
        .take(half_nb_best)
        .map(|(idx, _)| *idx)
        .collect();

    // Apply three criteria (OR logic) for positive features
    let mut selected_positive = HashSet::new();
    for (&feature_idx, &count) in &positive_counts {
        let in_very_best = very_best_positive.contains(&feature_idx);
        let freq_above_threshold = count >= min_freq_count;
        let in_top_half = top_positive_features.contains(&feature_idx);

        if in_very_best || freq_above_threshold || in_top_half {
            selected_positive.insert(feature_idx);
        }
    }

    // Apply three criteria (OR logic) for negative features
    let mut selected_negative = HashSet::new();
    for (&feature_idx, &count) in &negative_counts {
        let in_very_best = very_best_negative.contains(&feature_idx);
        let freq_above_threshold = count >= min_freq_count;
        let in_top_half = top_negative_features.contains(&feature_idx);

        if in_very_best || freq_above_threshold || in_top_half {
            selected_negative.insert(feature_idx);
        }
    }

    // Guarantee at least 50% of top features from each sign (mask mechanism)
    for (idx, _) in sorted_positive.iter().take(half_nb_best / 2) {
        selected_positive.insert(*idx);
    }
    for (idx, _) in sorted_negative.iter().take(half_nb_best / 2) {
        selected_negative.insert(*idx);
    }

    // Combine positive and negative features
    let mut all_features: Vec<usize> = selected_positive.into_iter().collect();
    all_features.extend(selected_negative.into_iter());

    debug!(
        "Features kept for RATIO: {} ({} positive, {} negative) | threshold: {}/{} models, veryBest: top {}% = {} models, nb_best/2: {}",
        all_features.len(),
        all_features.iter().filter(|&&idx| positive_counts.contains_key(&idx)).count(),
        all_features.iter().filter(|&&idx| negative_counts.contains_key(&idx)).count(),
        min_freq_count,
        total_models,
        top_models_pct,
        top_models_count,
        half_nb_best
    );

    all_features
}

/// Generates an individual based on selected features and their classes.
/// This individual will be then used as a pattern for generating populations.
///
/// # Arguments
///
/// * `data` - The data containing feature selection and classes.
/// * `language` - The language type for the individual.
/// * `data_type` - The data type for the individual.
/// * `param` - Parameters for individual generation.
///
/// # Returns
///
/// An individual containing all features assigned coefficients based on their classes.
pub fn generate_individual(data: &Data, language: u8, data_type: u8, param: &Param) -> Individual {
    let mut features = BTreeMap::new();
    for &feature_idx in &data.feature_selection {
        if let Some(&feature_class) = data.feature_class.get(&feature_idx) {
            let coefficient = if feature_class == 0 {
                if language != 0 {
                    -1
                } else {
                    0
                }
            } else {
                1
            };

            features.insert(feature_idx, coefficient);
        }
    }

    let mut ind = Individual::new();
    ind.features = features.clone();
    ind.k = features.len();
    ind.language = language;
    ind.data_type = data_type;
    ind.epsilon = param.general.data_type_epsilon;
    if param.general.threshold_ci_n_bootstrap > 0 {
        ind.cls.threshold_ci = Some(ThresholdCI {
            lower: 0.0,
            upper: 0.0,
            rejection_rate: 0.0,
        });
    }
    ind
}

//-----------------------------------------------------------------------------
// Beam core functions
//-----------------------------------------------------------------------------

/// Beam search methods
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum BeamMethod {
    /// Limited exhaustive search (combinatorial), testing all combinations up to a certain size.
    /// Suitable for smaller feature sets due to combinatorial explosion.
    /// Predomics terbeam-like approach.
    #[serde(alias = "combinatorial")]
    LimitedExhaustive,
    /// Incremental parallel feature addition, building models by adding one feature at a time.
    /// More scalable for larger feature sets.
    /// Leeds to larger model.
    #[serde(alias = "incremental")]
    ParallelForward,
}

/// Main Beam algorithm function
///
/// # Arguments
///
/// * `data` - The dataset to operate on.
/// * `_no_overfit_data` - Optional dataset for overfitting checks (deprecated).
/// * `initial_pop` - Optional initial population (to implement).
/// * `param` - Parameters for the Beam algorithm.
/// * `running` - Atomic boolean to control the running state of the algorithm.
///
/// # Returns
///
/// A vector of populations generated during the Beam search process.
pub fn beam(
    data: &mut Data,
    _no_overfit_data: &mut Option<Data>,
    _initial_pop: &mut Option<Population>,
    param: &Param,
    running: Arc<AtomicBool>,
) -> Vec<Population> {
    let time = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(param.general.seed);

    cinfo!(
        param.general.display_colorful,
        "\x1b[1;96mLaunching Beam algorithm for a feature interval [{}, {}]\x1b[0m",
        param.beam.k_start,
        param.beam.k_stop
    );

    // Select feature in the algorithm to avoid data leakage
    data.select_features(param);
    debug!("FEATURES {:?}", data.feature_class);

    // Building the GPU assay and checking the prerequisites
    let gpu_assay = get_gpu_assay(data, param);

    // Initialize first population
    let base_pop = generate_pop(data, param);

    cinfo!(
        param.general.display_colorful,
        "{}",
        display_epoch_legend(param)
    );
    let populations = iterative_growth(&base_pop, &data, &gpu_assay, param, running, &mut rng);

    let elapsed = time.elapsed();
    info!(
        "Beam algorithm ({} mode) computed {:?} generations in {:.2?}",
        format!("{:?}", param.beam.method),
        populations.len(),
        elapsed
    );

    if populations.is_empty() {
        error!("Beam did not produce any results because the criteria for selecting the best features was too restrictive. Please lower best_models_ci_alpha to allow results.")
    }

    populations
}

/// Generates the initial population for the Beam algorithm.
///
/// # Arguments
///
/// * `data` - The dataset to operate on.
/// * `param` - Parameters for the Beam algorithm.
///
/// # Returns
///
/// A population of individuals generated from the initial feature combinations.
pub fn generate_pop(data: &Data, param: &Param) -> Population {
    let initial_combinations = generate_combinations(&data.feature_selection, param.beam.k_start);
    let combinations = initial_combinations.clone();

    let pattern_ind = generate_individual(&data, TERNARY_LANG, RAW_TYPE, &param);
    let mut pop =
        pop_from_combinations(combinations.clone(), pattern_ind, param.beam.k_start, param);

    debug!("{} individuals generated", pop.individuals.len());

    pop = pop.sort();

    pop
}

/// Iteratively grows the population by adding features based on the best models from the previous generation.
///
/// # Arguments
///
/// * `base_pop` - The initial population to start from.
/// * `data` - The dataset to operate on.
/// * `gpu_assay` - Optional GPU assay for computations.
/// * `param` - Parameters for the Beam algorithm.
/// * `running` - Atomic boolean to control the running state of the algorithm.
/// * `rng` - Random number generator for stochastic processes.
///
/// # Returns
///
/// A vector of populations generated during the iterative growth process.
pub fn iterative_growth(
    base_pop: &Population,
    data: &Data,
    gpu_assay: &Option<GpuAssay>,
    param: &Param,
    running: Arc<AtomicBool>,
    rng: &mut ChaCha8Rng,
) -> Vec<Population> {
    let mut epoch = param.beam.k_start;
    let mut cv: Option<CV> = None;
    let mut populations: Vec<Population> = vec![];

    let mut data_rng = rng.clone();
    //let mut evolution_rng = rng.clone();

    // Prepare epoch associated data
    let epoch_data = if param.cv.overfit_penalty != 0.0 {
        let folds_nb = if param.cv.inner_folds > 1 {
            param.cv.inner_folds
        } else {
            3
        };
        info!("Learning on {:?}-folds.", folds_nb);
        cv = Some(CV::new_from_param(&data, param, &mut data_rng, folds_nb));
        Data::new()
    } else {
        data.clone()
    };

    // Clean data before process
    let mut pop = base_pop.clone();
    pop.compute_hash();
    let _clone_number = pop.remove_clone();

    // Create GPU assays once for CV (will be reused across all epochs)
    let gpu_assays_per_fold = if let Some(ref cv) = cv {
        create_gpu_assays_for_folds_beam(cv, &param)
    } else {
        vec![]
    };

    // Fitting base population on data
    if let Some(ref cv) = cv {
        debug!("Fitting population on folds...");
        pop.fit_on_folds(cv, &param, &gpu_assays_per_fold);
    } else {
        debug!("Fitting population...");
        pop.fit(&epoch_data, &mut None, gpu_assay, &None, param);
    }

    pop = pop.sort();

    let mut last_pop = Population::new();
    //Grow!
    loop {
        epoch += 1;

        // Stop the loop to avoid a panic! if previous generation has not k features
        if epoch != 1 && pop.individuals[0].k < epoch - 2 {
            cinfo!(
                param.general.display_colorful,
                "\x1b[1;91mLimit reached: new models contain all pertinent features\x1b[0m"
            );

            if last_pop.individuals.len() > 0 {
                if param.general.keep_trace {
                    populations.push(pop);
                } else {
                    populations = vec![last_pop]
                }
            } else {
                if !param.general.keep_trace {
                    populations = vec![last_pop]
                }
            }

            break;
        }

        debug!("Generating models with {:?} features...", epoch);
        debug!(
            "[k={:?}] initial population length = {:?}",
            epoch,
            pop.individuals.len()
        );

        // Compute best population
        // If best_models_ci_alpha > 1, use percentage-based selection (Predomics-like approach)
        // Otherwise, use FBM (Family of Best Models) with binomial confidence interval
        let best_pop = if param.beam.best_models_criterion > 1.0 {
            debug!(
                "Using percentage-based selection: top {:.1}% models",
                param.beam.best_models_criterion
            );
            pop.select_first_pct(param.beam.best_models_criterion).0
        } else {
            debug!(
                "Using FBM selection with alpha = {}",
                param.beam.best_models_criterion
            );
            pop.select_best_population_with_method(
                param.beam.best_models_criterion,
                &param.beam.fbm_ci_method,
            )
        };
        debug!(
            "Kept {:?} individuals from the best models",
            best_pop.individuals.len()
        );
        let best_pop = ensure_parent_feature_coverage(best_pop, &pop, data.feature_selection.len());

        // Generate new population based on best one - reuse GPU assays
        last_pop = pop;
        pop = grow(
            best_pop,
            data,
            &mut cv,
            param,
            gpu_assay,
            &gpu_assays_per_fold,
            epoch,
        );

        cinfo!(
            param.general.display_colorful,
            "{}",
            display_epoch(&pop, param, epoch)
        );

        // Stop critera
        let mut need_to_break = false;

        // Stop the loop if someone kill the program
        if !running.load(Ordering::Relaxed) {
            need_to_break = true;
        }

        // If the generated population is empty, stop it
        if pop.individuals.len() == 0 {
            need_to_break = true;
        }

        if param.beam.k_stop == epoch {
            info!("Limite reached...");
            need_to_break = true;
        }

        if need_to_break {
            if pop.individuals.len() > 0 {
                if param.general.keep_trace {
                    populations.push(pop);
                } else {
                    populations = vec![pop]
                }
            } else {
                if !param.general.keep_trace {
                    populations = vec![last_pop]
                }
            }
            break;
        }

        if param.general.keep_trace {
            populations.push(pop.clone())
        };
    }

    populations
}

/// Minimum number of distinct features the parents of a level must cover (when the data has
/// that many selected features) for the next level to have enough combinations to choose from.
pub const MIN_PARENT_FEATURES: usize = 10;

/// Extends the parents of a level, in fitness order, until they cover at least
/// [`MIN_PARENT_FEATURES`] distinct features (or every one of the `n_selected` features).
///
/// A percentage-based selection on a small level (for example 10% of the 21 singletons of a
/// dataset with 21 selected features) keeps so few parents, hence so few features, that the next
/// level has one or two candidate combinations, often rejected by the sign rules of the language:
/// Beam then stops with no result. Populations whose parents already cover enough features are
/// returned unchanged, so the usual runs are not affected.
pub fn ensure_parent_feature_coverage(
    mut best_pop: Population,
    pop: &Population,
    n_selected: usize,
) -> Population {
    let target = MIN_PARENT_FEATURES.min(n_selected);
    let mut covered: HashSet<usize> = best_pop
        .individuals
        .iter()
        .flat_map(|ind| ind.features.keys().copied())
        .collect();
    if covered.len() >= target {
        return best_pop;
    }
    let kept: HashSet<u64> = best_pop.individuals.iter().map(|ind| ind.hash).collect();
    let before = best_pop.individuals.len();
    for ind in pop.individuals.iter() {
        if covered.len() >= target {
            break;
        }
        if kept.contains(&ind.hash) {
            continue;
        }
        covered.extend(ind.features.keys().copied());
        best_pop.individuals.push(ind.clone());
    }
    if best_pop.individuals.len() > before {
        debug!(
            "Extended the parents from {} to {} models so that they cover {} features (minimum {})",
            before,
            best_pop.individuals.len(),
            covered.len(),
            target
        );
    }
    best_pop
}

/// Grows a new population from the best models of the previous generation.
///
/// # Arguments
///
/// * `best_pop` - The best population from the previous generation.
/// * `data` - The dataset to operate on.
/// * `cv` - Optional cross-validation structure for fitting.
/// * `param` - Parameters for the Beam algorithm.
/// * `gpu_assay` - Optional GPU assay for computations.
/// * `gpu_assays_per_fold` - GPU assays for each fold in cross-validation.
/// * `epoch` - The current epoch number.
///
/// # Returns
///
/// A new population generated from the k-1 best models.
pub fn grow(
    best_pop: Population,
    data: &Data,
    cv: &mut Option<CV>,
    param: &Param,
    gpu_assay: &Option<GpuAssay>,
    gpu_assays_per_fold: &Vec<(Option<GpuAssay>, Option<GpuAssay>)>,
    epoch: usize,
) -> Population {
    let pattern_ind = generate_individual(data, TERNARY_LANG, RAW_TYPE, param);

    // Get pertinent features to use it for the new iteration
    // If best_models_ci_alpha > 1, use frequency-based feature selection
    // Otherwise, keep all unique features from best models
    let features_to_keep = if param.beam.best_models_criterion > 1.0 {
        // Check if RATIO language is used - requires special balanced selection
        // Avoid RATIO balanced selection at k=1->2 as it produce empty individuals
        let languages: Vec<u8> = param
            .general
            .language
            .split(",")
            .map(|l| base_language(language(l)))
            .collect();
        if languages.contains(&RATIO_LANG) && epoch > 2 {
            // Use R-like approach with 1% threshold and balanced pos/neg selection
            select_features_for_ratio(&best_pop, 1.0, 10.0, best_pop.individuals.len())
        } else {
            // For non-RATIO languages, use 1% threshold (R default)
            select_features_from_best_with_frequency(&best_pop, 1.0, 10.0)
        }
    } else {
        select_features_from_best(&best_pop)
    };

    // OR languages: children that group the new feature into an existing clause (or open a new one)
    let or_children = if uses_or_language(param) {
        grow_or(&best_pop, &features_to_keep, data, epoch, param)
    } else {
        vec![]
    };

    let combinations = match param.beam.method {
        BeamMethod::LimitedExhaustive => combine(features_to_keep, epoch, data, param),
        BeamMethod::ParallelForward => increment(best_pop, features_to_keep, param),
    };

    if combinations.is_empty() && or_children.is_empty() {
        debug!(
            "No valid combinations for k={}; returning empty population...",
            epoch
        );
        return Population::new();
    }

    debug!(
        "{:?} unique combinations of features generated",
        combinations.len()
    );

    let mut new_pop = pop_from_combinations(combinations, pattern_ind, epoch, param);

    if !or_children.is_empty() {
        debug!("{} clause (OR) models generated", or_children.len());
        new_pop.individuals.extend(or_children);
        let clones = remove_equivalent_models(&mut new_pop);
        debug!(
            "{} duplicated models removed after merging OR models",
            clones
        );
    }

    // Fit new population - reuse GPU assays
    if let Some(ref cv) = cv {
        debug!("Fitting children on folds...");
        new_pop.fit_on_folds(cv, &param, gpu_assays_per_fold);
    } else {
        debug!("Fitting children...");
        new_pop.fit(&data, &mut None, gpu_assay, &None, param);
    }

    new_pop = new_pop.sort();
    new_pop
}

/// Generate new combinations Mk + 1 feature_to_keep for next step.
/// Combinations are limited both by kept Mk maximum (param.beam.max_nb_of_models) and features_to_keep (param.beam.best_models_criterion)
/// Combinations are currently generated at each epoch in each languages and data_type
///
/// # Arguments
///
/// * `best_pop` - Population of best models (sorted by fit)
/// * `features_to_keep` - Features to keep for generating new combinations
/// * `param` - Parameters for the Beam algorithm
///
/// # Returns
///
/// A vector of new feature combinations for the next generation.
pub fn increment(
    best_pop: Population,
    features_to_keep: Vec<usize>,
    param: &Param,
) -> Vec<Vec<usize>> {
    debug!("Selecting best combinations...");
    let potential_combinations = best_pop.individuals.len() * features_to_keep.len();

    let mut reduced_best_pop = Population::new();

    if potential_combinations > param.beam.max_nb_of_models && param.beam.max_nb_of_models != 0 {
        let max_parents = param.beam.max_nb_of_models / features_to_keep.len();
        let min_parents = std::cmp::min(5, best_pop.individuals.len());
        let adjusted_parents = std::cmp::max(max_parents, min_parents);

        debug!("Limiting parent models from {} to {} to respect max_nb_of_models={} (with {} features)",
            best_pop.individuals.len(), adjusted_parents, param.beam.max_nb_of_models, features_to_keep.len());

        reduced_best_pop.individuals = best_pop.individuals
            [..std::cmp::min(adjusted_parents, best_pop.individuals.len())]
            .to_vec();
    } else {
        reduced_best_pop.individuals = best_pop.individuals;
    }

    let best_combinations: Vec<Vec<usize>> = reduced_best_pop
        .individuals
        .clone()
        .par_iter()
        .map(|ind| ind.features.keys().cloned().collect())
        .collect();
    debug!(
        "Computing {} new combinations with these features...",
        best_combinations.len()
    );

    combine_with_best(best_combinations.clone(), &features_to_keep)
}

/// Removes the models of a level that are the same model as an earlier one, and returns how many.
///
/// The hash of a model covers its features (and its clauses once one groups several features),
/// not its language or data type. A level holds every combination in each requested language and
/// data type, so deduplicating on the hash alone would keep only the first of those variants,
/// dropping for instance the `prev` and `log` versions of every model. Two models are the same
/// only when hash, data type and language agree, where an OR model made of singleton clauses
/// counts as its base language (it computes exactly the base-language model).
fn remove_equivalent_models(pop: &mut Population) -> usize {
    let mut seen: HashSet<(u64, u8, u8)> = HashSet::with_capacity(pop.individuals.len());
    let before = pop.individuals.len();
    pop.individuals.retain(|ind| {
        let grouped = ind
            .clauses
            .as_ref()
            .map_or(false, |clauses| clauses.iter().any(|c| c.len() > 1));
        let lang = if grouped {
            ind.language
        } else {
            base_language(ind.language)
        };
        seen.insert((ind.hash, lang, ind.data_type))
    });
    before - pop.individuals.len()
}

/// Returns true when at least one OR (clause) language is requested in `general.language`.
fn uses_or_language(param: &Param) -> bool {
    param
        .general
        .language
        .split(",")
        .any(|l| is_or_language(language(l)))
}

/// Coefficient of a feature from its class association (1 for class 1, -1 for class 0).
fn feature_coefficient(data: &Data, feature: usize) -> Option<i8> {
    data.feature_class
        .get(&feature)
        .map(|&class| if class == 0 { -1 } else { 1 })
}

/// Grows clause (OR) models from the best models of the previous level.
///
/// Every parent (classic models count as OR models with singleton clauses) is extended by one
/// feature of `features_to_keep` in two ways: as a new singleton clause, or merged into an existing
/// clause of the same sign whose size is below `beam.max_clause_size` (0 = unlimited). Children are
/// produced for each requested OR language, with the sign rules of its base language (Binary-OR:
/// positive features only; Ternary-OR without negative feature becomes Binary-OR; Ratio-OR needs
/// both signs). Singleton-only children share the hash of the corresponding classic model, so the
/// caller deduplicates with `remove_clone`.
///
/// Parents are taken in order of fitness until the estimated number of children exceeds
/// `beam.max_nb_of_models` (at least `min(5, parents)` parents are kept). The construction uses
/// no randomness and iterates sorted structures only, so it is deterministic.
pub fn grow_or(
    best_pop: &Population,
    features_to_keep: &[usize],
    data: &Data,
    epoch: usize,
    param: &Param,
) -> Vec<Individual> {
    let or_languages: Vec<u8> = {
        let mut langs: Vec<u8> = param
            .general
            .language
            .split(",")
            .map(language)
            .filter(|&l| is_or_language(l))
            .collect();
        langs.dedup();
        langs
    };
    if or_languages.is_empty() || best_pop.individuals.is_empty() {
        return vec![];
    }
    let max_clause = param.beam.max_clause_size;
    let max_models = param.beam.max_nb_of_models;

    // Parent budget: estimated children = new features × (1 + clauses) × OR languages
    let min_parents = std::cmp::min(5, best_pop.individuals.len());
    let mut parents: Vec<&Individual> = Vec::new();
    let mut estimated = 0usize;
    for (i, parent) in best_pop.individuals.iter().enumerate() {
        let new_features = features_to_keep
            .iter()
            .filter(|f| !parent.features.contains_key(f))
            .count();
        let n = new_features * (1 + parent.effective_clauses().len()) * or_languages.len();
        if max_models != 0 && estimated + n > max_models && i >= min_parents {
            debug!(
                "Limiting OR parent models from {} to {} to respect max_nb_of_models={}",
                best_pop.individuals.len(),
                i,
                max_models
            );
            break;
        }
        parents.push(parent);
        estimated += n;
    }

    let mut children: Vec<Individual> = Vec::new();
    for parent in parents {
        let parent_clauses = parent.effective_clauses();
        for &f in features_to_keep {
            if parent.features.contains_key(&f) {
                continue;
            }
            let coef = match feature_coefficient(data, f) {
                Some(c) => c,
                None => continue,
            };

            // Candidate clause structures: f alone, or f merged into a same-sign clause
            let mut candidates: Vec<Vec<Vec<usize>>> = Vec::new();
            let mut alone = parent_clauses.clone();
            alone.push(vec![f]);
            candidates.push(alone);
            for (ci, clause) in parent_clauses.iter().enumerate() {
                if parent.clause_coefficient(clause) == coef
                    && (max_clause == 0 || clause.len() < max_clause)
                {
                    let mut merged = parent_clauses.clone();
                    merged[ci].push(f);
                    candidates.push(merged);
                }
            }

            for &or_lang in &or_languages {
                for clauses in &candidates {
                    let mut child = Individual::child(parent);
                    child.features = parent.features.clone();
                    child.features.insert(f, coef);
                    let has_negative = child.features.values().any(|&c| c < 0);
                    let has_positive = child.features.values().any(|&c| c > 0);
                    let lang = match base_language(or_lang) {
                        BINARY_LANG => {
                            if has_negative {
                                continue;
                            }
                            BINARY_OR_LANG
                        }
                        TERNARY_LANG => {
                            if !has_positive {
                                continue;
                            }
                            if has_negative {
                                or_lang
                            } else {
                                BINARY_OR_LANG
                            }
                        }
                        RATIO_LANG => {
                            if !has_positive || !has_negative {
                                continue;
                            }
                            or_lang
                        }
                        _ => continue,
                    };
                    child.language = lang;
                    child.clauses = Some(clauses.clone());
                    child.canonicalize_clauses();
                    child.k = child.features.len();
                    child.epoch = epoch;
                    child.parents = Some(vec![parent.hash]);
                    if child.k != epoch {
                        continue;
                    }
                    child.compute_hash();
                    children.push(child);
                }
            }
        }
    }
    children
}

/// Generate all possible combinations between the features_to_keep
/// Combinations are limited by features_to_keep (by param.beam.best_models_criterion)
/// These features can be limited with param.beam.max_nb_of_models
///
/// # Arguments
///
/// * `features_to_keep` - Features to keep for generating new combinations
/// * `k` - Size of combinations to generate
/// * `data` - The dataset to operate on.
/// * `param` - Parameters for the Beam algorithm
///
/// # Returns
///
/// A vector of new feature combinations for the next generation.
pub fn combine(
    features_to_keep: Vec<usize>,
    k: usize,
    data: &Data,
    param: &Param,
) -> Vec<Vec<usize>> {
    let mut languages: Vec<u8> = param
        .general
        .language
        .split(",")
        .map(|l| base_language(language(l)))
        .collect();
    languages.dedup();
    let mut combinations: Vec<Vec<usize>>;
    let bin_combinations: Vec<Vec<usize>>;

    let mut new_features_to_keep = features_to_keep.clone();
    let mut features_to_keep_neg: Vec<usize> = vec![];
    let mut features_to_keep_pos: Vec<usize> = vec![];
    let mut bin_features_to_keep: Vec<usize> = vec![];

    let possible_nb = binomial_coefficient(features_to_keep.len() as u128, k as u128);

    if possible_nb > param.beam.max_nb_of_models as u128 && param.beam.max_nb_of_models != 0 {
        let max_nb: usize =
            max_n_for_combinations(k as u128, param.beam.max_nb_of_models as u128) as usize;

        // Get features rank
        let iter = data
            .feature_selection
            .iter()
            .copied()
            .filter(|idx| features_to_keep.contains(idx))
            .filter_map(|idx| {
                let class = *data.feature_class.get(&idx)?;
                let value = *data.feature_significance.get(&idx)?;
                Some((idx, class, value))
            });

        let (class_0_features, class_1_features): (Vec<_>, Vec<_>) =
            iter.partition(|&(_, class, _)| class == 0);

        // For Binary languages, pick directly max_nb positive-associated features to avoid different ind_k within an iteration (like 10+10 features Ternary vs 10 features Binary for k=20)
        if languages.contains(&BINARY_LANG) {
            bin_features_to_keep = class_1_features
                .iter()
                .take(max_nb)
                .map(|&(index, _, _)| index)
                .collect();
            if bin_features_to_keep.len() <= k {
                debug!("Limit reached for Binary: skipping Binary...");
                languages.retain(|&x| x != BINARY_LANG);
            }
        }

        // For ternary and ratio, smartly pick the higher feature count leading to stay under max_nb_of_models
        if languages.contains(&TERNARY_LANG) || languages.contains(&RATIO_LANG) {
            let ideal_nb = max_nb / 2;
            let f0_nb = class_0_features.len();
            let f1_nb = class_1_features.len();
            if f0_nb < ideal_nb && f1_nb >= (ideal_nb + (ideal_nb - f0_nb)) {
                if max_nb > ideal_nb * 2 && f1_nb >= (ideal_nb + 1 + (ideal_nb - f0_nb)) {
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(f0_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(ideal_nb + 1 + (ideal_nb - f0_nb))
                        .map(|&(index, _, _)| index)
                        .collect();
                } else {
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(f0_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(ideal_nb + (ideal_nb - f0_nb))
                        .map(|&(index, _, _)| index)
                        .collect();
                }
            } else if f1_nb < ideal_nb && f0_nb >= (ideal_nb + (ideal_nb - f1_nb)) {
                if max_nb > ideal_nb * 2 && f0_nb >= (ideal_nb + 1 + (ideal_nb - f1_nb)) {
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(ideal_nb + (ideal_nb + 1 - f1_nb))
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(f1_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                } else {
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(ideal_nb + (ideal_nb - f1_nb))
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(f1_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                }
            } else {
                // if ideal_nb can be reached by both or can't be, .take(ideal_nb) (if less take stops before)
                if max_nb > ideal_nb * 2 {
                    // if max_nb is odd, take one additionnal positive-associated feature
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(ideal_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(ideal_nb + 1)
                        .map(|&(index, _, _)| index)
                        .collect();
                } else {
                    features_to_keep_neg = class_0_features
                        .iter()
                        .take(ideal_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                    features_to_keep_pos = class_1_features
                        .iter()
                        .take(ideal_nb)
                        .map(|&(index, _, _)| index)
                        .collect();
                }
            }
            new_features_to_keep = features_to_keep_neg.clone();
            new_features_to_keep.extend(features_to_keep_pos.clone());
        }

        if languages.contains(&BINARY_LANG)
            && (languages.contains(&TERNARY_LANG) || languages.contains(&RATIO_LANG))
        {
            warn!("Too many features (leading to {} > {} models). Feature ideal count = {}. Keeping {}+{} features ({} {}-associated for Binary)", possible_nb, param.beam.max_nb_of_models, max_nb, features_to_keep_neg.len(), features_to_keep_pos.len(), bin_features_to_keep.len(), data.classes.get(1).unwrap_or(&"class1".to_string()));
            combinations = generate_combinations(&new_features_to_keep, k);
            bin_combinations = generate_combinations(&bin_features_to_keep, k);
            combinations.extend(bin_combinations);
        } else if languages.contains(&TERNARY_LANG) || languages.contains(&RATIO_LANG) {
            warn!("Too many features (leading to {} > {} models). Feature ideal count = {}. Keeping only {}+{} features.", possible_nb, param.beam.max_nb_of_models, max_nb, features_to_keep_neg.len(), features_to_keep_pos.len());
            combinations = generate_combinations(&new_features_to_keep, k);
        } else {
            warn!("Too many features (leading to {} > {} models). Feature ideal count = {}. Keeping {} {}-associated features for Binary", possible_nb, param.beam.max_nb_of_models, max_nb, bin_features_to_keep.len(), data.classes.get(1).unwrap_or(&"class1".to_string()));
            combinations = generate_combinations(&bin_features_to_keep, k);
        }
    } else {
        combinations = generate_combinations(&new_features_to_keep, k);
    }

    combinations
}

/// Extracts and keeps the n best models across a collection of populations.
///
/// # Arguments
///
/// * `collection` - A vector of populations to extract models from.
/// * `n` - The number of best models to keep.
///
/// # Returns
///
/// A population containing the n best models based on their fitness.
pub fn keep_n_best_model_within_collection(collection: &Vec<Population>, n: usize) -> Population {
    let mut all_models = Population::new();
    for population in collection {
        for individual in population.individuals.clone() {
            all_models.individuals.push(individual);
        }
    }
    all_models = all_models.sort();

    let best_n_pop;
    if all_models.individuals.len() > n as usize && n as usize != 0 {
        best_n_pop = Population {
            individuals: all_models.individuals.clone()[..n as usize].to_vec(),
        }
    } else {
        best_n_pop = all_models
    }
    best_n_pop
}

/// Build GPU assay if GPU is enabled and max_nb_of_models is compatible with GPU memory
///
/// # Arguments
///
/// * `data` - The dataset to operate on.
/// * `param` - Parameters for the Beam algorithm.
///
/// # Returns
///
/// An optional GPU assay if conditions are met, otherwise None.
fn get_gpu_assay(data: &Data, param: &Param) -> Option<GpuAssay> {
    if param.general.gpu && uses_or_language(param) {
        warn!("OR languages are scored on CPU: the GPU kernels do not implement clause maxima. Running without GPU.");
        return None;
    }
    let languages: Vec<u8> = param
        .general
        .language
        .split(",")
        .map(language)
        .filter(|x| *x != POW2_LANG)
        .collect();
    let data_types: Vec<u8> = param.general.data_type.split(",").map(data_type).collect();
    let lang_data_combinations = languages.len() * data_types.len();

    let gpu_assay = if param.general.gpu {
        let buffer_binding_size = GpuAssay::get_max_buffer_size(&param.gpu) as usize;
        let gpu_max_nb_models =
            buffer_binding_size / (data.sample_len * std::mem::size_of::<f32>());
        if param.beam.max_nb_of_models == 0 {
            warn!("GPU requires a maximum number of models. Setting max_nb_of_models={} to prevent crashes.", 
                gpu_max_nb_models / lang_data_combinations);
            None
        } else if (param.beam.max_nb_of_models as usize) * lang_data_combinations
            > gpu_max_nb_models
        {
            warn!("GPU requires a maximum number of models that you exceed (GPU max_nb_of_models = {}). \
            \nAccording to the input parameters, please fix max_nb_of_models to {} \
            \nIf your configuration supports it and you know what you're doing, consider alternatively increasing the size of the buffers to {:.0} MB (do not forget to adjust the total size accordingly) \
            \nThis Gpredomics session will therefore be launched without a GPU.", gpu_max_nb_models,
            gpu_max_nb_models/lang_data_combinations,
            ((param.beam.max_nb_of_models*lang_data_combinations) as usize * data.sample_len * std::mem::size_of::<f32>()) as f64 / (1024.0 * 1024.0)+1.0);
            None
        } else {
            let max_nb = (param.beam.max_nb_of_models as usize) * lang_data_combinations;
            Some(GpuAssay::new(
                &data.X,
                &data.feature_selection,
                data.sample_len,
                max_nb,
                &param.gpu,
            ))
        }
    } else {
        None
    };

    gpu_assay
}

/// Creates GPU assays for each fold when inner CV is enabled with GPU for beam algorithm
///
/// # Arguments
///
/// * `cv` - The cross-validation structure containing folds.
/// * `param` - Parameters for the Beam algorithm.
///
/// # Returns
///
/// A vector of tuples containing optional GPU assays for validation and training sets for each fold.
fn create_gpu_assays_for_folds_beam(
    cv: &CV,
    param: &Param,
) -> Vec<(Option<GpuAssay>, Option<GpuAssay>)> {
    if !param.general.gpu || uses_or_language(param) {
        return vec![(None, None); cv.validation_folds.len()];
    }

    let languages: Vec<u8> = param
        .general
        .language
        .split(",")
        .map(language)
        .filter(|x| *x != POW2_LANG)
        .collect();
    let data_types: Vec<u8> = param.general.data_type.split(",").map(data_type).collect();
    let lang_data_combinations = languages.len() * data_types.len();

    cv.validation_folds.iter().enumerate().map(|(idx, fold)| {
        let buffer_binding_size = GpuAssay::get_max_buffer_size(&param.gpu) as usize;

        // GPU assay for validation fold
        let gpu_max_nb_models_val = buffer_binding_size / (fold.sample_len * std::mem::size_of::<f32>());
        let val_assay = if param.beam.max_nb_of_models == 0 {
            warn!("GPU cannot be used for validation fold {}: max_nb_of_models is 0", idx);
            None
        } else if (param.beam.max_nb_of_models as usize) * lang_data_combinations > gpu_max_nb_models_val {
            warn!("GPU cannot be used for validation fold {}: requires max {} models but {} requested",
                idx, gpu_max_nb_models_val, param.beam.max_nb_of_models * lang_data_combinations as usize);
            None
        } else {
            let max_nb = (param.beam.max_nb_of_models as usize) * lang_data_combinations;
            Some(GpuAssay::new(&fold.X, &fold.feature_selection, fold.sample_len, max_nb, &param.gpu))
        };

        // GPU assay for training set
        let training_set = &cv.training_sets[idx];
        let gpu_max_nb_models_train = buffer_binding_size / (training_set.sample_len * std::mem::size_of::<f32>());
        let train_assay = if param.beam.max_nb_of_models == 0 {
            warn!("GPU cannot be used for training set {}: max_nb_of_models is 0", idx);
            None
        } else if (param.beam.max_nb_of_models as usize) * lang_data_combinations > gpu_max_nb_models_train {
            warn!("GPU cannot be used for training set {}: requires max {} models but {} requested",
                idx, gpu_max_nb_models_train, param.beam.max_nb_of_models * lang_data_combinations as usize);
            None
        } else {
            let max_nb = (param.beam.max_nb_of_models as usize) * lang_data_combinations;
            Some(GpuAssay::new(&training_set.X, &training_set.feature_selection, training_set.sample_len, max_nb, &param.gpu))
        };

        (val_assay, train_assay)
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::individual::{AdditionalMetrics, ClassificationMetrics};

    fn create_test_individual() -> Individual {
        Individual {
            cls: ClassificationMetrics {
                auc: 0.4,
                specificity: 0.15,
                sensitivity: 0.16,
                accuracy: 0.23,
                threshold: 42.0,
                threshold_ci: None,
                additional: AdditionalMetrics {
                    mcc: None,
                    f1_score: None,
                    npv: None,
                    ppv: None,
                    g_mean: None,
                },
            },
            features: vec![(0, 1), (1, -1), (2, 1), (3, 0)].into_iter().collect(),
            fit: 0.8,
            k: 42,
            epoch: 42,
            language: 0,
            data_type: 0,
            hash: 0,
            epsilon: f64::MIN_POSITIVE,
            parents: None,
            betas: None,
            clauses: None,
        }
    }

    fn singleton(feature: usize, fit: f64, hash: u64) -> Individual {
        let mut ind = create_test_individual();
        ind.features = vec![(feature, 1)].into_iter().collect();
        ind.k = 1;
        ind.fit = fit;
        ind.hash = hash;
        ind
    }

    #[test]
    fn parent_feature_coverage_extends_small_levels_in_fitness_order() {
        // A level of 12 singletons sorted by fit; a 10% selection keeps one parent.
        let pop = Population {
            individuals: (0..12)
                .map(|i| singleton(100 + i, 1.0 - i as f64 / 100.0, i as u64 + 1))
                .collect(),
        };
        let best = Population {
            individuals: vec![pop.individuals[0].clone()],
        };

        let extended = ensure_parent_feature_coverage(best.clone(), &pop, 12);
        assert_eq!(extended.individuals.len(), MIN_PARENT_FEATURES);
        let features: Vec<usize> = extended
            .individuals
            .iter()
            .map(|i| *i.features.keys().next().unwrap())
            .collect();
        assert_eq!(features, (100..110).collect::<Vec<usize>>());

        // Fewer selected features than the minimum: every model of the level becomes a parent.
        let small = Population {
            individuals: pop.individuals[..4].to_vec(),
        };
        let extended = ensure_parent_feature_coverage(best.clone(), &small, 4);
        assert_eq!(extended.individuals.len(), 4);

        // Parents that already cover enough features are returned unchanged.
        let wide = Population {
            individuals: pop.individuals[..10].to_vec(),
        };
        let unchanged = ensure_parent_feature_coverage(wide.clone(), &pop, 12);
        assert_eq!(unchanged.individuals.len(), 10);

        // Models already among the parents are not added twice.
        let mut dup = pop.clone();
        dup.individuals.insert(1, pop.individuals[0].clone());
        let extended = ensure_parent_feature_coverage(best, &dup, 12);
        assert_eq!(extended.individuals.len(), MIN_PARENT_FEATURES);
    }

    #[test]
    fn test_generate_combinations() {
        let ind: Individual = create_test_individual();
        let combination: Vec<Vec<usize>> =
            generate_combinations(&ind.features.keys().cloned().collect(), 2);
        let truth: Vec<Vec<usize>> = vec![
            vec![0, 3],
            vec![0, 2],
            vec![0, 1],
            vec![3, 2],
            vec![3, 1],
            vec![2, 1],
        ];

        let sorted_combination: Vec<Vec<usize>> = combination
            .into_iter()
            .map(|mut vec| {
                vec.sort();
                vec
            })
            .collect();

        let sorted_truth: Vec<Vec<usize>> = truth
            .into_iter()
            .map(|mut vec| {
                vec.sort();
                vec
            })
            .collect();

        assert_eq!(
            sorted_combination.len(),
            sorted_truth.len(),
            "Combinatorial of 2 out of 4 is 6 but the generated vector contain {:?} combinations",
            sorted_combination.len()
        );
        sorted_combination.iter().for_each(|vec| {
            assert!(
                sorted_truth.contains(vec),
                "{:?} is not a valid combination of length two for 0,1,2,3",
                vec
            );
        });
    }

    #[test]
    fn test_combine_with_best() {
        let ind: Individual = create_test_individual();
        let truth: Vec<Vec<usize>> = vec![vec![0, 1, 2], vec![0, 1, 3], vec![0, 2, 3]];

        // Generate sorted combinations to allow comparaison
        let combinations = generate_combinations(&ind.features.keys().cloned().collect(), 2);
        let mut sorted_combination: Vec<Vec<usize>> = combinations
            .into_iter()
            .map(|mut vec| {
                vec.sort();
                vec
            })
            .collect();
        sorted_combination.sort();

        // Combine the first 2 combinations with features of ind and sort it to allow comparaison
        let combined = combine_with_best(
            sorted_combination.into_iter().take(2).collect(),
            &ind.features.keys().cloned().collect(),
        );
        let sorted_combined: Vec<Vec<usize>> = combined
            .into_iter()
            .map(|mut vec| {
                vec.sort();
                vec
            })
            .collect();

        assert_eq!(sorted_combined.len(), truth.len(), "Combining [0, 1] and [0, 2] with 0/1/2/3 should lead to 3 new combinations ({:?} combinations generated)", sorted_combined.len());
        sorted_combined.iter().for_each(|vec| {
            assert!(
                truth.contains(vec),
                "Two best combinations [0, 1] and [0, 2] completed with 0/1/2/3 can't lead to {:?}",
                vec
            );
        });
    }

    fn create_test_individual_for_test_pop_from_combinations() -> Individual {
        Individual {
            cls: ClassificationMetrics {
                auc: 0.4,
                specificity: 0.15,
                sensitivity: 0.16,
                accuracy: 0.23,
                threshold: 42.0,
                threshold_ci: None,
                additional: AdditionalMetrics {
                    mcc: None,
                    f1_score: None,
                    npv: None,
                    ppv: None,
                    g_mean: None,
                },
            },
            features: vec![(0, 1), (1, -1), (2, 1), (3, 0)].into_iter().collect(),
            fit: 0.8,
            k: 4,
            epoch: 42,
            language: TERNARY_LANG,
            data_type: 0,
            hash: 0,
            epsilon: f64::MIN_POSITIVE,
            parents: None,
            betas: None,
            clauses: None,
        }
    }

    #[test]
    fn test_pop_from_combinations_ternary_only() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![
            vec![0, 1], // (0,1), (1,-1) → valid
            vec![0, 2], // (0,1), (2,1) → valid
            vec![0, 3], // (0,1) only → rejected (k=1)
        ];

        let mut param = Param::default();
        param.general.language = "ter".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        // Assert: population not empty
        assert!(
            !generated.individuals.is_empty(),
            "Population should not be empty for TERNARY language"
        );

        // Assert: all individuals have k=2
        for individual in &generated.individuals {
            assert_eq!(
                individual.k, 2,
                "All individuals must have k=2, got k={} with features {:?}",
                individual.k, individual.features
            );
        }

        // Assert: specific combination exists
        let features: Vec<Vec<(usize, i8)>> = generated
            .individuals
            .iter()
            .map(|ind| {
                let mut f: Vec<_> = ind
                    .features
                    .iter()
                    .map(|(feat, coeff)| (*feat, *coeff))
                    .collect();
                f.sort();
                f
            })
            .collect();

        assert!(
            features
                .iter()
                .any(|f| f.len() == 2 && f.contains(&(0, 1)) && f.contains(&(1, -1))),
            "Should have generated [0,1] with features [(0,1), (1,-1)]"
        );
    }

    #[test]
    fn test_pop_from_combinations_binary_only() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![
            vec![0, 2], // (0,1), (2,1) → valid for BINARY
            vec![0, 1], // has (1,-1) → invalid for BINARY
        ];

        let mut param = Param::default();
        param.general.language = "bin".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        // Assert: at least one individual
        assert!(
            !generated.individuals.is_empty(),
            "Should generate at least one BINARY individual from [0,2]"
        );

        // Assert: all are BINARY
        for individual in &generated.individuals {
            assert_eq!(
                individual.language, BINARY_LANG,
                "All individuals should be BINARY"
            );

            // Assert: only positive coefficients
            for (_, coeff) in &individual.features {
                assert!(
                    *coeff > 0,
                    "BINARY must only have positive coefficients, found {}",
                    coeff
                );
            }

            assert_eq!(individual.k, 2, "BINARY individual must have k=2");
        }

        // Assert: [0,2] was extracted
        let has_0_2 = generated.individuals.iter().any(|ind| {
            ind.features.contains_key(&0)
                && ind.features.contains_key(&2)
                && ind.features.get(&0) == Some(&1)
                && ind.features.get(&2) == Some(&1)
        });
        assert!(has_0_2, "Should have generated [0,2]");
    }

    #[test]
    fn test_pop_from_combinations_mixed_languages() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![
            vec![0, 1], // TERNARY only
            vec![0, 2], // Both BINARY and TERNARY
        ];

        let mut param = Param::default();
        param.general.language = "bin,ter".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        assert!(
            !generated.individuals.is_empty(),
            "Should generate individuals"
        );

        let mut _ternary_count = 0;
        let mut _binary_count = 0;

        for individual in &generated.individuals {
            match individual.language {
                TERNARY_LANG => _ternary_count += 1,
                BINARY_LANG => _binary_count += 1,
                _ => panic!("Unexpected language"),
            }

            assert_eq!(individual.k, 2, "All must have k=2");

            // Verify constraints per language
            if individual.language == BINARY_LANG {
                for (_, coeff) in &individual.features {
                    assert!(*coeff > 0, "BINARY: only positive");
                }
            }
        }
    }

    #[test]
    fn test_pop_from_combinations_zero_coefficient_filtering() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![vec![0, 3]]; // (3,0) will be filtered → k=1

        let mut param = Param::default();
        param.general.language = "ter".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        // Should be rejected because k < expected_k
        assert_eq!(
            generated.individuals.len(),
            0,
            "Should reject [0,3]: k=1 < expected_k=2"
        );
    }

    #[test]
    fn test_pop_from_combinations_auto_conversion() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![vec![0, 2]]; // No negatives → auto-converts

        let mut param = Param::default();
        param.general.language = "ter".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        assert!(
            !generated.individuals.is_empty(),
            "Should generate individual"
        );

        for individual in &generated.individuals {
            assert_eq!(individual.k, 2, "Should have k=2");

            // All coefficients should be positive
            for (_, coeff) in &individual.features {
                assert!(*coeff > 0, "All coefficients should be positive");
            }
        }
    }

    #[test]
    fn test_pop_from_combinations_comprehensive() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        // Scenario 1: TERNARY valid
        {
            let combinations = vec![vec![0, 1]];
            let mut param = Param::default();
            param.general.language = "ter".to_string();
            param.general.data_type = "raw".to_string();

            let pop = pop_from_combinations(combinations, ind.clone(), 2, &param);
            assert_eq!(pop.individuals.len(), 1);
            assert_eq!(pop.individuals[0].k, 2);
        }

        // Scenario 2: BINARY valid
        {
            let combinations = vec![vec![0, 2]];
            let mut param = Param::default();
            param.general.language = "bin".to_string();
            param.general.data_type = "raw".to_string();

            let pop = pop_from_combinations(combinations, ind.clone(), 2, &param);
            assert_eq!(pop.individuals.len(), 1);
            assert_eq!(pop.individuals[0].k, 2);
        }

        // Scenario 3: Rejected
        {
            let combinations = vec![vec![0, 3]];
            let mut param = Param::default();
            param.general.language = "ter".to_string();
            param.general.data_type = "raw".to_string();

            let pop = pop_from_combinations(combinations, ind.clone(), 2, &param);
            assert_eq!(pop.individuals.len(), 0);
        }
    }

    #[test]
    fn test_binomial_coefficient_basic() {
        assert_eq!(binomial_coefficient(5, 2), 10);
        assert_eq!(binomial_coefficient(10, 3), 120);
        assert_eq!(binomial_coefficient(5, 0), 1);
        assert_eq!(binomial_coefficient(5, 5), 1);
        assert_eq!(binomial_coefficient(1, 0), 1);
        assert_eq!(binomial_coefficient(0, 0), 1);
    }

    #[test]
    fn test_binomial_coefficient_edge_cases() {
        // k > n should return 0
        assert_eq!(binomial_coefficient(3, 5), 0);

        // Large but valid combinations
        assert_eq!(binomial_coefficient(20, 10), 184756);
        assert_eq!(binomial_coefficient(15, 5), 3003);
    }

    #[test]
    #[should_panic]
    fn test_binomial_coefficient_overflow() {
        // Should panic on overflow (too many combinations)
        binomial_coefficient(1000, 500);
    }

    #[test]
    fn test_max_n_for_combinations_basic() {
        // For k=2, target=10
        // C(4,2) = 6, C(5,2) = 10, C(6,2) = 15
        let n = max_n_for_combinations(2, 10);
        assert_eq!(n, 5, "For k=2 and target=10, max n should be 5");

        // Verify boundaries
        assert!(binomial_coefficient(n, 2) <= 10);
        assert!(binomial_coefficient(n + 1, 2) > 10);
    }

    #[test]
    fn test_max_n_for_combinations_various() {
        // k=3, target=35
        // C(6,3) = 20, C(7,3) = 35, C(8,3) = 56
        let n = max_n_for_combinations(3, 35);
        assert_eq!(n, 7);

        // k=1, target=10
        let n = max_n_for_combinations(1, 10);
        assert_eq!(n, 10);

        // k=2, target=1
        let n = max_n_for_combinations(2, 1);
        assert_eq!(n, 2);
    }

    #[test]
    fn test_select_features_from_best() {
        let mut pop = Population::new();

        let mut ind1 = Individual::new();
        ind1.features = vec![(0, 1), (1, -1), (2, 1)].into_iter().collect();
        ind1.cls.auc = 0.9;

        let mut ind2 = Individual::new();
        ind2.features = vec![(1, 1), (3, 1), (5, -1)].into_iter().collect();
        ind2.cls.auc = 0.85;

        let mut ind3 = Individual::new();
        ind3.features = vec![(2, 1), (4, 1)].into_iter().collect();
        ind3.cls.auc = 0.88;

        pop.individuals = vec![ind1, ind2, ind3];

        let features = select_features_from_best(&pop);

        // Should contain all unique features
        assert!(features.contains(&0), "Should contain feature 0");
        assert!(features.contains(&1), "Should contain feature 1");
        assert!(features.contains(&2), "Should contain feature 2");
        assert!(features.contains(&3), "Should contain feature 3");
        assert!(features.contains(&4), "Should contain feature 4");
        assert!(features.contains(&5), "Should contain feature 5");
        assert_eq!(features.len(), 6, "Should have 6 unique features");
    }

    #[test]
    fn test_select_features_from_best_empty() {
        let pop = Population::new();
        let features = select_features_from_best(&pop);
        assert!(
            features.is_empty(),
            "Empty population should return no features"
        );
    }

    #[test]
    fn test_select_features_from_best_single() {
        let mut pop = Population::new();
        let mut ind = Individual::new();
        ind.features = vec![(10, 1), (20, -1)].into_iter().collect();
        pop.individuals = vec![ind];

        let features = select_features_from_best(&pop);
        assert_eq!(features.len(), 2);
        assert!(features.contains(&10));
        assert!(features.contains(&20));
    }

    #[test]
    fn test_select_features_from_best_with_frequency_basic() {
        let mut pop = Population::new();

        // Create 10 individuals with overlapping features
        for i in 0..10 {
            let mut ind = Individual::new();
            ind.fit = 0.9 - (i as f64 * 0.01); // Decreasing fit

            // Feature 0 appears in all (100%)
            // Feature 1 appears in first 5 (50%)
            // Feature 2 appears in first 2 (20%)
            // Feature 3 appears only in first 1 (10%)
            ind.features.insert(0, 1);
            if i < 5 {
                ind.features.insert(1, 1);
            }
            if i < 2 {
                ind.features.insert(2, 1);
            }
            if i < 1 {
                ind.features.insert(3, 1);
            }

            pop.individuals.push(ind);
        }

        // Test with min_freq=10%, top=10%
        let features = select_features_from_best_with_frequency(&pop, 10.0, 10.0);

        // Feature 0: 100% frequency → kept
        // Feature 1: 50% frequency → kept
        // Feature 2: 20% frequency → kept
        // Feature 3: 10% frequency OR in top 10% (1 model) → kept
        assert!(features.contains(&0), "Feature 0 should be kept (100%)");
        assert!(features.contains(&1), "Feature 1 should be kept (50%)");
        assert!(features.contains(&2), "Feature 2 should be kept (20%)");
        assert!(
            features.contains(&3),
            "Feature 3 should be kept (in top 10%)"
        );
    }

    #[test]
    fn test_select_features_from_best_with_frequency_threshold() {
        let mut pop = Population::new();

        // Create 10 individuals
        for i in 0..10 {
            let mut ind = Individual::new();
            ind.fit = 0.9 - (i as f64 * 0.01);

            // Feature 0: appears 2 times (20%) - above 10% threshold
            if i < 2 {
                ind.features.insert(0, 1);
            }
            // Feature 1: appears 1 time (10%) - at threshold
            if i < 1 {
                ind.features.insert(1, 1);
            }
            // Feature 2: appears 0 times in top 90%, but all have feature 99
            ind.features.insert(99, 1);

            pop.individuals.push(ind);
        }

        let features = select_features_from_best_with_frequency(&pop, 10.0, 10.0);

        assert!(features.contains(&0), "Feature 0 at 20% should be kept");
        assert!(
            features.contains(&1),
            "Feature 1 at 10% or in top 10% should be kept"
        );
        assert!(features.contains(&99), "Feature 99 at 100% should be kept");
    }

    #[test]
    fn test_select_features_from_best_with_frequency_empty() {
        let pop = Population::new();
        let features = select_features_from_best_with_frequency(&pop, 10.0, 10.0);
        assert!(
            features.is_empty(),
            "Empty population should return no features"
        );
    }

    #[test]
    fn test_select_features_from_best_with_frequency_single_model() {
        let mut pop = Population::new();
        let mut ind = Individual::new();
        ind.features.insert(5, 1);
        ind.features.insert(10, -1);
        ind.fit = 0.95;
        pop.individuals.push(ind);

        let features = select_features_from_best_with_frequency(&pop, 10.0, 10.0);

        // With 1 model, it's both 100% frequency and top 10%
        assert_eq!(features.len(), 2);
        assert!(features.contains(&5));
        assert!(features.contains(&10));
    }

    #[test]
    fn test_pop_from_combinations_ratio_requires_both_signs() {
        let ind = create_test_individual_for_test_pop_from_combinations();

        let combinations = vec![
            vec![0, 1], // (0,1), (1,-1) → valid RATIO (has both signs)
            vec![0, 2], // (0,1), (2,1) → invalid RATIO (only positive)
        ];

        let mut param = Param::default();
        param.general.language = "ratio".to_string();
        param.general.data_type = "raw".to_string();

        let generated = pop_from_combinations(combinations, ind, 2, &param);

        // Should only generate the combination with both signs
        assert!(
            !generated.individuals.is_empty(),
            "Should generate at least one RATIO individual"
        );

        for individual in &generated.individuals {
            assert_eq!(individual.language, RATIO_LANG, "All should be RATIO");

            // Verify each individual has both positive and negative coefficients
            let has_positive = individual.features.values().any(|&c| c > 0);
            let has_negative = individual.features.values().any(|&c| c < 0);

            assert!(
                has_positive && has_negative,
                "RATIO individual must have both positive and negative features, found: {:?}",
                individual.features
            );
            assert_eq!(individual.k, 2, "Should have k=2");
        }
    }

    #[test]
    fn test_select_features_for_ratio_balanced_selection() {
        let mut pop = Population::new();

        // Create 20 individuals with various positive/negative features
        for i in 0..20 {
            let mut ind = Individual::new();
            ind.fit = 0.95 - (i as f64 * 0.01); // Decreasing fit

            // Positive features (appear with different frequencies)
            if i < 18 {
                ind.features.insert(0, 1);
            } // 90% frequency
            if i < 10 {
                ind.features.insert(1, 1);
            } // 50% frequency
            if i < 4 {
                ind.features.insert(2, 1);
            } // 20% frequency
            if i < 1 {
                ind.features.insert(3, 1);
            } // 5% frequency

            // Negative features (appear with different frequencies)
            if i < 16 {
                ind.features.insert(10, -1);
            } // 80% frequency
            if i < 8 {
                ind.features.insert(11, -1);
            } // 40% frequency
            if i < 3 {
                ind.features.insert(12, -1);
            } // 15% frequency
            if i < 1 {
                ind.features.insert(13, -1);
            } // 5% frequency

            pop.individuals.push(ind);
        }

        let features = select_features_for_ratio(&pop, 1.0, 10.0, 20);

        // Should select features from both signs
        assert!(
            features.contains(&0),
            "High frequency positive feature should be kept"
        );
        assert!(
            features.contains(&10),
            "High frequency negative feature should be kept"
        );

        // Count positive and negative features
        let pos_count = features.iter().filter(|&&f| f < 10).count();
        let neg_count = features.iter().filter(|&&f| f >= 10).count();

        assert!(pos_count > 0, "Should have positive features");
        assert!(neg_count > 0, "Should have negative features");

        debug!(
            "RATIO selection: {} positive, {} negative features",
            pos_count, neg_count
        );
    }

    #[test]
    fn test_select_features_for_ratio_guarantees_top_features() {
        let mut pop = Population::new();

        // Create population where some features are rare but important
        for i in 0..10 {
            let mut ind = Individual::new();
            ind.fit = 0.9 - (i as f64 * 0.01);

            // Top model has rare positive feature
            if i == 0 {
                ind.features.insert(99, 1); // Rare positive
            }

            // All models have common features
            ind.features.insert(0, 1); // Common positive
            ind.features.insert(10, -1); // Common negative

            pop.individuals.push(ind);
        }

        let features = select_features_for_ratio(&pop, 1.0, 10.0, 10);

        // Feature 99 appears in veryBest (top 10%) so should be kept
        assert!(
            features.contains(&99),
            "Feature in veryBest should be kept even if rare"
        );
        assert!(
            features.contains(&0),
            "Common positive feature should be kept"
        );
        assert!(
            features.contains(&10),
            "Common negative feature should be kept"
        );
    }

    #[test]
    fn test_keep_n_best_model_within_collection() {
        let mut pop1 = Population::new();
        let mut ind1 = Individual::new();
        ind1.cls.auc = 0.9;
        ind1.fit = 0.9;
        pop1.individuals = vec![ind1];

        let mut pop2 = Population::new();
        let mut ind2 = Individual::new();
        ind2.cls.auc = 0.95;
        ind2.fit = 0.95;
        let mut ind3 = Individual::new();
        ind3.cls.auc = 0.85;
        ind3.fit = 0.85;
        pop2.individuals = vec![ind2, ind3];

        let mut pop3 = Population::new();
        let mut ind4 = Individual::new();
        ind4.cls.auc = 0.92;
        ind4.fit = 0.92;
        pop3.individuals = vec![ind4];

        let collection = vec![pop1, pop2, pop3];
        let best = keep_n_best_model_within_collection(&collection, 2);

        assert_eq!(best.individuals.len(), 2, "Should keep only 2 best");
        assert_eq!(
            best.individuals[0].cls.auc, 0.95,
            "First should have highest AUC"
        );
        assert_eq!(
            best.individuals[1].cls.auc, 0.92,
            "Second should have second highest AUC"
        );
    }

    #[test]
    fn test_keep_n_best_model_within_collection_request_more_than_available() {
        let mut pop1 = Population::new();
        let mut ind1 = Individual::new();
        ind1.cls.auc = 0.9;
        ind1.fit = 0.9;
        pop1.individuals = vec![ind1];

        let collection = vec![pop1];
        let best = keep_n_best_model_within_collection(&collection, 10);

        // Should return all available (1) even though we asked for 10
        assert_eq!(best.individuals.len(), 1);
    }

    #[test]
    fn test_keep_n_best_model_within_collection_empty() {
        let collection: Vec<Population> = vec![];
        let best = keep_n_best_model_within_collection(&collection, 5);
        assert_eq!(best.individuals.len(), 0);
    }

    #[test]
    fn test_get_gpu_assay_disabled() {
        // Create minimal data
        let mut data = Data::new();
        data.samples = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        data.sample_len = 3;
        data.feature_len = 5;

        let mut param = Param::default();
        param.general.gpu = false;

        let gpu_assay = get_gpu_assay(&data, &param);
        assert!(
            gpu_assay.is_none(),
            "GPU assay should be None when disabled"
        );
    }

    #[test]
    #[ignore = "Requires GPU hardware - run with 'cargo test -- --ignored' if GPU is available"]
    fn test_get_gpu_assay_enabled() {
        // Create minimal data with some X values
        let mut data = Data::new();
        data.samples = vec!["s1".to_string(), "s2".to_string()];
        data.sample_len = 2;
        data.feature_len = 2;
        data.feature_selection = vec![0, 1];
        data.X.insert((0, 0), 1.0);
        data.X.insert((0, 1), 0.5);
        data.X.insert((1, 0), 0.3);
        data.X.insert((1, 1), 0.8);

        let mut param = Param::default();
        param.general.gpu = true;
        param.gpu.fallback_to_cpu = true;
        param.beam.max_nb_of_models = 10;

        let gpu_assay = get_gpu_assay(&data, &param);
        assert!(
            gpu_assay.is_some(),
            "GPU assay should be created when enabled with fallback"
        );
    }

    #[test]
    fn test_increment_basic() {
        // Create a population with one individual with k=2
        let mut best_pop = Population::new();
        let mut ind = Individual::new();
        ind.features = vec![(0, 1), (1, -1)].into_iter().collect();
        ind.k = 2;
        best_pop.individuals = vec![ind];

        let features_to_keep = vec![0, 1, 2, 3];
        let param = Param::default();

        let combinations = increment(best_pop, features_to_keep, &param);

        // Should generate combinations of size k+1 = 3
        assert!(!combinations.is_empty(), "Should generate combinations");
        for combo in &combinations {
            assert_eq!(combo.len(), 3, "All combinations should have size k+1=3");
        }

        // Combinations should include features from original + new features
        // [0,1] + one of [2,3] → [0,1,2] or [0,1,3]
        assert!(combinations
            .iter()
            .any(|c| c.contains(&0) && c.contains(&1) && c.contains(&2)));
        assert!(combinations
            .iter()
            .any(|c| c.contains(&0) && c.contains(&1) && c.contains(&3)));
    }

    #[test]
    fn test_combine_basic() {
        let features = vec![0, 1, 2];
        let k = 2;

        // Create minimal data
        let mut data = Data::new();
        data.samples = vec!["s1".to_string()];
        data.sample_len = 1;
        data.feature_len = 3;

        let mut param = Param::default();
        param.beam.max_nb_of_models = 1000;

        let combinations = combine(features.clone(), k, &data, &param);

        // C(3,2) = 3 combinations expected
        assert_eq!(
            combinations.len(),
            3,
            "Should generate C(3,2)=3 combinations"
        );

        // Check all expected combinations exist
        let contains_01 = combinations
            .iter()
            .any(|c| c.len() == 2 && c.contains(&0) && c.contains(&1));
        let contains_02 = combinations
            .iter()
            .any(|c| c.len() == 2 && c.contains(&0) && c.contains(&2));
        let contains_12 = combinations
            .iter()
            .any(|c| c.len() == 2 && c.contains(&1) && c.contains(&2));

        assert!(contains_01, "Should contain [0,1]");
        assert!(contains_02, "Should contain [0,2]");
        assert!(contains_12, "Should contain [1,2]");
    }

    #[test]
    fn test_combine_with_limit() {
        let features: Vec<usize> = (0..20).collect();
        let k = 3;

        // Create minimal data with feature_class and feature_significance
        let mut data = Data::new();
        data.samples = vec!["s1".to_string()];
        data.sample_len = 1;
        data.feature_len = 20;
        data.feature_selection = features.clone();
        data.classes = vec!["class0".to_string(), "class1".to_string()];

        // Add feature classes and significance for the selection logic
        for i in 0..20 {
            data.feature_class.insert(i, if i % 2 == 0 { 0 } else { 1 });
            data.feature_significance.insert(i, (20 - i) as f64); // Higher significance for lower indices
        }

        let mut param = Param::default();
        param.beam.max_nb_of_models = 100; // Limit to 100 models

        let combinations = combine(features.clone(), k, &data, &param);

        // C(20,3) = 1140, but we limited to 100
        // The function should reduce the number of features considered
        assert!(
            combinations.len() <= 1140,
            "Should not exceed total possible combinations"
        );

        // May generate fewer combinations due to filtering, which is OK
        // The important thing is it doesn't crash and respects some limit
        if !combinations.is_empty() {
            // All should have size k
            for combo in &combinations {
                assert_eq!(combo.len(), k, "All combinations should have size k");
            }
        }
    }

    #[test]
    fn test_combine_k_equals_n() {
        let features = vec![0, 1, 2];
        let k = 3;

        let mut data = Data::new();
        data.samples = vec!["s1".to_string()];
        data.sample_len = 1;
        data.feature_len = 3;

        let mut param = Param::default();
        param.beam.max_nb_of_models = 1000;

        let combinations = combine(features.clone(), k, &data, &param);

        // C(3,3) = 1
        assert_eq!(combinations.len(), 1);
        assert_eq!(combinations[0].len(), 3);
    }

    #[test]
    fn test_combine_k_greater_than_n() {
        let features = vec![0, 1];
        let k = 3;

        let mut data = Data::new();
        data.samples = vec!["s1".to_string(), "s2".to_string()];
        data.sample_len = 2;
        data.feature_len = 2;

        let mut param = Param::default();
        param.beam.max_nb_of_models = 1000;

        let combinations = combine(features.clone(), k, &data, &param);

        // C(2,3) = 0, impossible
        assert!(combinations.is_empty(), "Should return empty when k > n");
    }
}

#[cfg(test)]
mod or_language_tests {
    use super::*;
    use crate::individual::{RATIO_OR_LANG, TERNARY_OR_LANG};

    /// 4 features: 0,1 associated with class 1 (+1), 2,3 with class 0 (-1)
    fn data() -> Data {
        let mut d = Data::new();
        d.features = ["f0", "f1", "f2", "f3"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        d.feature_len = 4;
        d.sample_len = 2;
        d.feature_selection = vec![0, 1, 2, 3];
        d.feature_class.insert(0, 1);
        d.feature_class.insert(1, 1);
        d.feature_class.insert(2, 0);
        d.feature_class.insert(3, 0);
        d
    }

    fn param(languages: &str, max_clause_size: usize) -> Param {
        let mut p = Param::default();
        p.general.algo = "beam".to_string();
        p.general.language = languages.to_string();
        p.general.data_type = "raw".to_string();
        p.beam.max_clause_size = max_clause_size;
        p.beam.max_nb_of_models = 0;
        p
    }

    fn parent(features: &[(usize, i8)], clauses: Option<&[&[usize]]>, language: u8) -> Individual {
        let mut ind = Individual::new();
        ind.features = features.iter().copied().collect();
        ind.k = ind.features.len();
        ind.language = language;
        ind.clauses = clauses.map(|c| c.iter().map(|x| x.to_vec()).collect());
        ind.compute_hash();
        ind
    }

    #[test]
    fn pop_from_combinations_builds_singleton_clauses_for_or_languages() {
        let d = data();
        let p = param("ter-or,ratio-or", 3);
        let pattern = generate_individual(&d, TERNARY_LANG, RAW_TYPE, &p);
        let pop = pop_from_combinations(vec![vec![0, 2], vec![0, 1]], pattern, 2, &p);
        // [0,2] -> Ternary-OR and Ratio-OR; [0,1] (positive only) -> Binary-OR, Ratio-OR rejected
        let langs: Vec<u8> = pop.individuals.iter().map(|i| i.language).collect();
        assert_eq!(langs, vec![TERNARY_OR_LANG, RATIO_OR_LANG, BINARY_OR_LANG]);
        for ind in &pop.individuals {
            assert_eq!(ind.k, 2);
            assert_eq!(
                ind.clauses,
                Some(vec![
                    vec![0],
                    vec![ind.features.keys().nth(1).copied().unwrap()]
                ])
            );
            assert!(ind.clauses_are_valid().is_ok());
        }
        // Same combination, classic language: no clauses, same hash as the singleton OR model
        let classic = pop_from_combinations(
            vec![vec![0, 2]],
            generate_individual(&d, TERNARY_LANG, RAW_TYPE, &p),
            2,
            &param("ter", 3),
        );
        assert_eq!(classic.individuals[0].clauses, None);
        assert_eq!(classic.individuals[0].hash, pop.individuals[0].hash);
    }

    #[test]
    fn grow_or_opens_or_extends_clauses() {
        let d = data();
        let p = param("ter-or", 3);
        // Parent (f0 ∨ f1) - f2, k=3 ; new feature f3 (negative)
        let mut best = Population::new();
        best.individuals.push(parent(
            &[(0, 1), (1, 1), (2, -1)],
            Some(&[&[0, 1], &[2]]),
            TERNARY_OR_LANG,
        ));
        let children = grow_or(&best, &[0, 1, 2, 3], &d, 4, &p);
        // f3 alone, or merged into the negative clause [2]; never into the positive clause
        let structures: Vec<Vec<Vec<usize>>> = children
            .iter()
            .map(|c| c.clauses.clone().unwrap())
            .collect();
        assert_eq!(
            structures,
            vec![
                vec![vec![0, 1], vec![2], vec![3]],
                vec![vec![0, 1], vec![2, 3]]
            ]
        );
        for c in &children {
            assert_eq!(c.k, 4);
            assert_eq!(c.language, TERNARY_OR_LANG);
            assert_eq!(c.features[&3], -1);
            assert_eq!(c.epoch, 4);
            assert_eq!(c.parents, Some(vec![best.individuals[0].hash]));
            assert!(c.clauses_are_valid().is_ok());
        }
        assert_ne!(children[0].hash, children[1].hash);

        // max_clause_size = 1 forbids merging
        let only_alone = grow_or(&best, &[3], &d, 4, &param("ter-or", 1));
        assert_eq!(only_alone.len(), 1);
        assert_eq!(
            only_alone[0].clauses,
            Some(vec![vec![0, 1], vec![2], vec![3]])
        );

        // Deterministic
        let again = grow_or(&best, &[0, 1, 2, 3], &d, 4, &p);
        assert_eq!(again, children);
    }

    #[test]
    fn grow_or_applies_base_language_sign_rules() {
        let d = data();
        // Classic ternary parent f0 - f2 seen as singleton clauses
        let mut best = Population::new();
        best.individuals
            .push(parent(&[(0, 1), (2, -1)], None, TERNARY_LANG));

        // Binary-OR: a parent with a negative feature yields nothing
        assert!(grow_or(&best, &[1, 3], &d, 3, &param("bin-or", 3)).is_empty());

        // Ternary-OR: f1 alone or merged with f0; f3 alone or merged with f2
        let ter = grow_or(&best, &[1, 3], &d, 3, &param("ter-or", 3));
        assert_eq!(ter.len(), 4);
        assert!(ter
            .iter()
            .all(|c| c.language == TERNARY_OR_LANG && c.k == 3));

        // Ratio-OR needs both signs: a positive-only parent gets no positive child
        let mut pos_only = Population::new();
        pos_only
            .individuals
            .push(parent(&[(0, 1)], None, BINARY_LANG));
        let ratio = grow_or(&pos_only, &[1, 2], &d, 2, &param("ratio-or", 3));
        assert_eq!(ratio.len(), 1);
        assert_eq!(ratio[0].language, RATIO_OR_LANG);
        assert_eq!(ratio[0].features[&2], -1);

        // Ternary-OR without negative feature becomes Binary-OR
        let ter_pos = grow_or(&pos_only, &[1], &d, 2, &param("ter-or", 3));
        assert_eq!(ter_pos.len(), 2);
        assert!(ter_pos.iter().all(|c| c.language == BINARY_OR_LANG));
    }

    #[test]
    fn grow_or_respects_the_model_budget() {
        let d = data();
        let mut best = Population::new();
        for i in 0..10 {
            let mut ind = parent(&[(0, 1), (2, -1)], None, TERNARY_LANG);
            ind.fit = 1.0 - i as f64 * 0.01;
            best.individuals.push(ind);
        }
        let mut p = param("ter-or", 3);
        p.beam.max_nb_of_models = 1; // forces the floor of min(5, parents) parents
        let children = grow_or(&best, &[1, 3], &d, 3, &p);
        // 5 parents × 2 features × (alone + merge) = 20 children before deduplication
        assert_eq!(children.len(), 20);
    }
}

#[cfg(test)]
mod equivalent_models_tests {
    use super::*;
    use crate::individual::{
        BINARY_OR_LANG, LOG_TYPE, PREVALENCE_TYPE, RAW_TYPE, TERNARY_LANG, TERNARY_OR_LANG,
    };

    fn model(language: u8, data_type: u8, clauses: Option<Vec<Vec<usize>>>) -> Individual {
        let mut ind = Individual::new();
        ind.features = [(1usize, 1i8), (2, 1), (3, -1)].into_iter().collect();
        ind.k = 3;
        ind.language = language;
        ind.data_type = data_type;
        ind.clauses = clauses;
        ind.compute_hash();
        ind
    }

    #[test]
    fn data_type_and_language_variants_are_kept() {
        let singletons = Some(vec![vec![1], vec![2], vec![3]]);
        let grouped = Some(vec![vec![1, 2], vec![3]]);
        let mut pop = Population {
            individuals: vec![
                model(TERNARY_LANG, RAW_TYPE, None),
                model(TERNARY_LANG, PREVALENCE_TYPE, None),
                model(TERNARY_LANG, LOG_TYPE, None),
                // same model as the first: singleton clauses compute the ternary model
                model(TERNARY_OR_LANG, RAW_TYPE, singletons.clone()),
                // a real clause model, in two data types
                model(TERNARY_OR_LANG, RAW_TYPE, grouped.clone()),
                model(TERNARY_OR_LANG, LOG_TYPE, grouped.clone()),
                // exact repeat of the previous one
                model(TERNARY_OR_LANG, LOG_TYPE, grouped.clone()),
                // same clauses, another OR language: a different model
                model(BINARY_OR_LANG, RAW_TYPE, grouped),
            ],
        };
        // all eight share the feature set, and the first four share the hash
        assert_eq!(pop.individuals[0].hash, pop.individuals[3].hash);
        let removed = remove_equivalent_models(&mut pop);
        assert_eq!(removed, 2);
        let kept: Vec<(u8, u8)> = pop
            .individuals
            .iter()
            .map(|i| (i.language, i.data_type))
            .collect();
        assert_eq!(
            kept,
            vec![
                (TERNARY_LANG, RAW_TYPE),
                (TERNARY_LANG, PREVALENCE_TYPE),
                (TERNARY_LANG, LOG_TYPE),
                (TERNARY_OR_LANG, RAW_TYPE),
                (TERNARY_OR_LANG, LOG_TYPE),
                (BINARY_OR_LANG, RAW_TYPE),
            ]
        );
    }
}
