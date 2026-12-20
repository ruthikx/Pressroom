export type PipelineNodeId =
  | 'plan'
  | 'research'
  | 'summarize'
  | 'write'
  | 'review'
  | 'human_review'
  | 'send';

export type NodeVisualStatus = 'idle' | 'active' | 'done' | 'paused' | 'skipped' | 'revising';

export interface PipelineStepDef {
  id: PipelineNodeId;
  label: string;
  subtitle: string;
}

export interface HealthResponse {
  status: string;
  groq_configured: boolean;
  model: string;
  temperature?: number;
  sender?: string;
  subscriber_count?: number;
  min_review_score?: number;
  min_articles?: number;
  max_articles?: number;
  rss_feed_count?: number;
  rss_feeds?: string[];
  default_goal: string;
  default_max_revisions: number;
}

export interface EditionSummary {
  id: string;
  issue_number: number;
  subject: string;
  preheader: string;
  sent_at: string;
  sender: string;
  recipient_count: number;
  html_file: string;
  markdown_file: string;
  log_file: string;
}

export interface EditionDetail {
  id: string;
  delivery: DeliveryLog;
  html_content: string;
  markdown_content: string;
}

export interface TraceEvent {
  step: string;
  status: string;
  message: string;
  timestamp: string;
  details: Record<string, unknown>;
}

export interface ToolCall {
  tool: string;
  summary: string;
  timestamp: string;
}

export interface NewsletterDraft {
  kicker?: string;
  subject: string;
  preheader: string;
  title: string;
  intro: string;
  trend_synthesis: string;
  sign_off: string;
}

export interface ArticleSummary {
  title: string;
  url: string;
  source: string;
  published_at: string;
  summary: string;
  why_it_matters: string;
}

export interface CritiqueResult {
  score: number;
  topic_relevance_score?: number;
  freshness_score?: number;
  factual_grounding_score?: number;
  audience_fit_score?: number;
  passed: boolean;
  needs_reresearch?: boolean;
  irrelevant_article_titles?: string[];
  suggested_queries?: string[];
  strengths: string[];
  issues: string[];
  revision_instructions: string;
}

export interface DeliveryLog {
  status: string;
  sent_at: string;
  sender: string;
  recipient_count: number;
  recipients_preview: string[];
  subject: string;
  preheader: string;
  html_file: string;
  markdown_file: string;
  log_file: string;
}

export interface AgentPlan {
  topic?: string;
  domain?: string;
  target_audience?: string;
  tone?: string;
  timeframe?: string;
  days_window?: number;
  search_queries?: string[];
}

export interface AgentState {
  goal?: string;
  mode?: 'autonomous' | 'hitl';
  status?: string;
  error?: string;
  plan?: AgentPlan;
  revision_count?: number;
  research_attempts?: number;
  raw_articles?: Record<string, unknown>[];
  summarized_articles?: ArticleSummary[];
  rejected_articles?: { title: string; url: string; reason: string }[];
  draft?: NewsletterDraft;
  html_content?: string;
  markdown_content?: string;
  critique?: CritiqueResult;
  delivery?: DeliveryLog;
  trace?: TraceEvent[];
  tool_calls?: ToolCall[];
}

export interface AgentRunResponse {
  thread_id: string;
  awaiting_approval: boolean;
  state: AgentState;
}

export interface StreamStartEvent {
  thread_id: string;
  mode: 'autonomous' | 'hitl';
  next_node: PipelineNodeId | null;
}

export interface StreamStepEvent {
  thread_id: string;
  node: PipelineNodeId;
  next_node: PipelineNodeId | null;
  loop_back: boolean;
  loop_kind?: '' | 'reresearch' | 'rewrite';
  badge: string;
  latest_trace: TraceEvent | null;
  state: AgentState;
}

export interface StreamHandlers {
  onStart?: (data: StreamStartEvent) => void;
  onStep?: (data: StreamStepEvent) => void;
  onComplete?: (data: AgentRunResponse) => void;
  onError?: (message: string) => void;
}
