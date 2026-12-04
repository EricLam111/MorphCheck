export interface BracketParams {
  wall_thickness: number;
  fillet_radius: number;
  flange_length: number;
  hole_radius: number;
  tip_load: number;
}

export interface SliderSpec {
  key: keyof BracketParams;
  label: string;
  unit: string;
  ui_min: number;
  ui_max: number;
  id_min: number;
  id_max: number;
  default: number;
  step: number;
}

export interface PresetItem {
  id: string;
  label: string;
  description: string;
  params: BracketParams;
}

export interface ConfigResponse {
  mode?: string;
  material_name: string;
  youngs_modulus_mpa: number;
  poisson_ratio: number;
  yield_strength_mpa: number;
  sliders: SliderSpec[];
  presets: PresetItem[];
  conformal: {
    alpha: number;
    quantile_q: number;
    epsilon: number;
    ood_width_threshold_mpa: number;
    yield_strength_mpa: number;
    num_cal_samples: number;
    cal_mean_width_mpa: number;
    cal_max_score: number;
  };
  mesh: {
    num_nodes: number;
    num_tets: number;
    surface_tris: number[];
    fixed_node_indices: number[];
    load_node_indices: number[];
  };
}

export interface PredictResponse {
  params: BracketParams;
  in_distribution_params: boolean;
  ood_param_keys: string[];
  coords: number[];
  nodal_von_mises: number[];
  nodal_uncertainty: number[];
  nodal_displacement: number[];
  point_peak_mpa: number;
  uncalibrated_peak_mpa: number;
  raw_uncertainty_mpa: number;
  uncertainty_width_mpa: number;
  conformal_upper_mpa: number;
  yield_strength_mpa: number;
  ood_width_threshold_mpa: number;
  should_escalate: boolean;
  escalation_reasons: string[];
  uncalibrated_verdict: "safe" | "unsafe";
  morphcheck_verdict: "safe_fast" | "escalate_to_solver";
  inference_ms: number;
  baseline_fea_ms: number;
  speedup_x: number;
}

export interface VerifyResponse {
  coords: number[];
  nodal_von_mises: number[];
  nodal_displacement: number[];
  true_peak_mpa: number;
  yield_strength_mpa: number;
  is_unsafe: boolean;
  solve_time_ms: number;
  solver_backend: string;
  prevented_false_negative: boolean;
}

export interface BenchmarkSample {
  index: number;
  wall_thickness: number;
  fillet_radius: number;
  flange_length: number;
  hole_radius: number;
  tip_load: number;
  true_peak_mpa: number;
  uncalibrated_pred_mpa: number;
  morphcheck_point_mpa: number;
  conformal_upper_mpa: number;
  uncertainty_width_mpa: number;
  is_unsafe: boolean;
  uncalibrated_false_negative: boolean;
  escalated: boolean;
  escalation_reasons: string[];
}

export interface SplitBenchmark {
  count: number;
  unsafe_count: number;
  uncalibrated_unsafe_false_negatives: number;
  morphcheck_unsafe_false_negatives: number;
  escalation_count: number;
  escalation_rate: number;
  peak_mae_mpa: number;
  peak_r2: number;
  mean_fea_ms: number;
  mean_gnn_ms: number;
  samples: BenchmarkSample[];
}

export interface BenchmarkReport {
  yield_strength_mpa: number;
  mean_fea_ms: number;
  mean_gnn_ms: number;
  speedup_factor: number;
  conformal: {
    alpha: number;
    quantile_q: number;
    ood_width_threshold_mpa: number;
    num_cal_samples: number;
  };
  id_test: SplitBenchmark;
  ood_test: SplitBenchmark;
}

export type FieldDisplayMode = "stress" | "uncertainty" | "fea";
