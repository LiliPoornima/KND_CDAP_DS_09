import { createContext, ReactNode, useContext, useState } from "react";

export interface InclusionDimensionEvidence {
  dimension: string;
  feature: string;
  individual_score: number;
  cluster_mean_score: number;
  difference_from_cluster_mean: number;
  observation: string;
}
export interface InclusionAction {
  dimension: string;
  reason: string;
  action: string;
  stakeholder?: string;
  monitor?: string;
}
export interface Component02AssessmentResult {
  result: {
    status: "success" | "incomplete" | string;
    message?: string;
    dimension_scores: Record<string, number | null>;
    components_available?: Record<string, number>;
    unavailable_dimensions?: string[];
    profile?: { cluster_id: number; profile_name: string; profile_description?: string; dimension_scores?: Record<string, number> };
    explanation?: { dimension_evidence?: InclusionDimensionEvidence[]; suggested_actions?: InclusionAction[]; interpretation_limits?: string[] };
    missing_data_policy?: string;
    interpretation_limit?: string;
  };
  shap_global: Array<{ cluster_id: number; feature: string; mean_absolute_shap_decision_score: number; rank_within_cluster: number }>;
}

interface ContextValue {
  assessment: Component02AssessmentResult | null;
  setAssessment: (value: Component02AssessmentResult | null) => void;
}
const Context = createContext<ContextValue | null>(null);

export function Component02WorkspaceProvider({ children }: { children: ReactNode }) {
  const [assessment, setAssessment] = useState<Component02AssessmentResult | null>(null);
  return <Context.Provider value={{ assessment, setAssessment }}>{children}</Context.Provider>;
}

export function useComponent02Workspace() {
  const context = useContext(Context);
  if (!context) throw new Error("useComponent02Workspace must be used inside Component02WorkspaceProvider");
  return context;
}
