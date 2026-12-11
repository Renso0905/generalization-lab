export interface HeatmapRecord {
  sample_id: string;
  contender_id: string;
  task: 'tact' | 'mand' | string;
  tier: string;
  concept_id: string;
  confounder_name: string;
  predicted_label: string;
  ground_truth_label: string;
  is_correct: boolean;
  focus_score: number;
  target_area_ratio: number;
  image_rel_path: string;
}

export interface ContenderReport {
  contender_id: string;
  model_name: string;
  method_name: string;
  k_shots: number;
  parameter_count: number;
  epochs?: number;
  train_steps: number;
  train_time_sec: number;
  inference_ms_per_sample: number;
  clean_macro: number;
  tier1_macro: number;
  generalization_gap: number;
  trap_capture_rate: number;
  tier2_abstention_acc: number;
  tier2_ood_auroc: number;
  tier3_macro: number;
  mean_focus_score: number;
  mand_lock_focus_score: number;
  clean_by_task: Record<string, number>;
  tier1_by_task: Record<string, number>;
  tier2_by_task: Record<string, number>;
  tier3_by_transfer: Record<string, number>;
  focus_by_task?: Record<string, number>;
  heatmaps: HeatmapRecord[];
}

export interface BracketGates {
  min_tier1: number;
  min_tier2: number;
  min_tier3: number;
  min_focus: number;
  max_gap: number;
  tier1_scope?: 'per_task' | 'overall' | string;
  tier2_scope?: 'per_task' | 'overall' | string;
}

export interface BracketSpec {
  id: string;
  name: string;
  description: string;
  max_k_shots: number;
  gates: BracketGates;
  max_params?: number | null;
  max_epochs?: number | null;
}

export interface BracketGateResult {
  gate_id: 'tier1' | 'tier2' | 'tier3' | 'focus' | 'gap' | string;
  label: string;
  actual: number;
  threshold: number;
  comparator: '>=' | '<=' | string;
  passed: boolean;
  margin: number;
  detail?: string | null;
  tasks_passed?: number | null;
  tasks_total?: number | null;
}

export interface BracketEntry {
  contender_id: string;
  model_name: string;
  method_name: string;
  k_shots: number;
  epochs?: number;
  parameter_count: number;
  eligible: boolean;
  disqualification_reason: string | null;
  passed_all_gates: boolean;
  status: 'PASS' | 'FAIL' | 'DISQUALIFIED' | string;
  gates_passed: number;
  gates_total: number;
  composite_score: number;
  gate_results: BracketGateResult[];
}

export interface BracketStandings {
  bracket: BracketSpec;
  winner_contender_id: string | null;
  passed_count: number;
  eligible_count: number;
  entries: BracketEntry[];
}

export interface RunSummary {
  run_id: string;
  created_at: string;
  device: string;
  assets_source: string;
  image_size: number;
  shortcut_strength: number;
  k_shots: number[];
  epoch_checkpoints?: number[];
  epochs: number;
  eval_episodes_per_split?: number;
  contenders: ContenderReport[];
  brackets?: BracketStandings[];
}

export interface RunIndexEntry {
  run_id: string;
  created_at: string;
  assets_source: string;
  device: string;
  k_shots: number[];
  epoch_checkpoints?: number[];
  summary_path: string;
}

export interface RunIndex {
  runs: RunIndexEntry[];
}

export interface LearningCurveSeries {
  seriesKey: string;
  label: string;
  modelName: string;
  methodName: string;
  points: Array<{
    kShots: number;
    clean: number;
    tier1: number;
    tier2: number;
    tier3: number;
    focus: number;
  }>;
}
