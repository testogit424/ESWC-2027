/*
 * Copyright © 2024 Anonymous
 *
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this file,
 * you can obtain one at https://mozilla.org/MPL/2.0/.
 */

//! Estimating what a plan will cost

pub mod estimator;

pub use estimator::{collect_pattern_variables, normalize_variable, CostConstants, CostEstimator};
