import { CommonModule } from '@angular/common';
import { Component, computed, inject, OnDestroy, OnInit, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  AgentRunResponse,
  AgentState,
  EditionSummary,
  HealthResponse,
  NodeVisualStatus,
  PipelineNodeId,
  PipelineStepDef,
  TraceEvent,
} from './models';
import { NewsletterAgentService } from './newsletter-agent.service';

type NavView = 'workspace' | 'editions' | 'settings';
type PreviewTab = 'preview' | 'markdown' | 'critique';

const GOAL_PRESETS: { label: string; prompt: string }[] = [
  {
    label: 'AI agents',
    prompt: 'Write a weekly roundup of the latest AI agent news for developers.',
  },
  {
    label: 'Coding tools',
    prompt:
      'Create a crisp developer newsletter on the latest autonomous coding agents and MCP tool releases.',
  },
  {
    label: 'Enterprise AI',
    prompt:
      'Produce a weekly executive briefing on enterprise AI agent deployments, governance, and automation.',
  },
];

@Component({
  selector: 'app-root',
  imports: [CommonModule, FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App implements OnInit, OnDestroy {
  private readonly api = inject(NewsletterAgentService);
  private abortController: AbortController | null = null;
  private timerHandle: number | null = null;
  private startedAt = 0;

  protected readonly todayLabel = new Intl.DateTimeFormat('en-US', {
    weekday: 'long',
    month: 'long',
    day: 'numeric',
    year: 'numeric',
  }).format(new Date());

  protected readonly presets = GOAL_PRESETS;
  protected readonly revisionOptions = [0, 1, 2, 3];

  protected readonly pipelineSteps: PipelineStepDef[] = [
    { id: 'plan', label: 'Plan', subtitle: 'Outline edition and story angles' },
    { id: 'research', label: 'Research', subtitle: 'Gather and analyze sources' },
    { id: 'summarize', label: 'Summarize', subtitle: 'Distill key developments into stories' },
    { id: 'write', label: 'Write', subtitle: 'Draft the newsletter in HTML + Markdown' },
    { id: 'review', label: 'Critique', subtitle: 'Self-review and improve' },
    { id: 'human_review', label: 'Editor approval', subtitle: 'Review and sign off before dispatch' },
    { id: 'send', label: 'Dispatch', subtitle: 'Save edition and export' },
  ];

  // Top nav & preview tabs
  protected readonly navView = signal<NavView>('workspace');
  protected readonly previewTab = signal<PreviewTab>('preview');
  protected readonly rawHtmlMode = signal(false);

  // API state
  protected readonly health = signal<HealthResponse | null>(null);
  protected readonly backendOffline = signal(false);
  protected readonly editions = signal<EditionSummary[]>([]);
  protected readonly editionsLoading = signal(false);
  protected readonly selectedEditionId = signal<string | null>(null);

  // Composer inputs
  protected readonly goal = signal(GOAL_PRESETS[0].prompt);
  protected readonly mode = signal<'autonomous' | 'hitl'>('autonomous');
  protected readonly maxRevisions = signal(2);
  protected readonly feedback = signal('');

  // Runtime & live pipeline signals
  protected readonly running = signal(false);
  protected readonly hasStarted = signal(false);
  protected readonly elapsedSec = signal(0);
  protected readonly error = signal('');
  protected readonly copied = signal(false);

  protected readonly threadId = signal<string | null>(null);
  protected readonly awaitingApproval = signal(false);
  protected readonly liveState = signal<AgentState | null>(null);
  protected readonly liveTrace = signal<TraceEvent[]>([]);
  protected readonly activeNode = signal<PipelineNodeId | null>(null);
  protected readonly nodeStatuses = signal<Record<PipelineNodeId, NodeVisualStatus>>(
    this.initialNodeStatuses('autonomous'),
  );
  protected readonly nodeBadges = signal<Partial<Record<PipelineNodeId, string>>>({});
  protected readonly loopBackActive = signal(false);
  protected readonly loopKind = signal<'' | 'reresearch' | 'rewrite'>('');
  protected readonly loopCount = signal(0);

  // Issue number derived from real saved editions
  protected readonly currentIssueLabel = computed(() => {
    const nextNum = Math.max(1, this.editions().length + (this.liveState()?.delivery ? 0 : 1));
    return `ISSUE ${nextNum.toString().padStart(3, '0')}`;
  });

  protected readonly workflowBadge = computed(() => {
    if (this.running()) {
      if (this.loopBackActive()) {
        return this.loopKind() === 'reresearch' ? 'Re-researching…' : 'Revising…';
      }
      return 'Running…';
    }
    if (this.awaitingApproval()) return 'Awaiting review';
    const status = this.liveState()?.status;
    if (status === 'sent') return 'Complete';
    if (status === 'cancelled') return 'Cancelled';
    if (status === 'insufficient_articles' || status === 'research_empty') return 'Needs sources';
    return 'Ready';
  });

  protected readonly workflowBadgeKind = computed<'ready' | 'running' | 'paused' | 'done' | 'cancelled'>(() => {
    if (this.running()) return 'running';
    if (this.awaitingApproval()) return 'paused';
    const status = this.liveState()?.status;
    if (status === 'sent') return 'done';
    if (status === 'cancelled' || status === 'insufficient_articles' || status === 'research_empty') return 'cancelled';
    return 'ready';
  });

  protected readonly formattedElapsed = computed(() => {
    const s = this.elapsedSec();
    const m = Math.floor(s / 60);
    const sec = (s % 60).toString().padStart(2, '0');
    return m > 0 ? `${m}:${sec}` : `${sec}s`;
  });

  protected readonly featuredStory = computed(() => {
    const list = this.liveState()?.summarized_articles ?? [];
    return list.length ? list[0] : null;
  });

  protected readonly secondaryStories = computed(() => {
    const list = this.liveState()?.summarized_articles ?? [];
    return list.slice(1);
  });

  protected readonly hasGeneratedContent = computed(() => {
    const s = this.liveState();
    return Boolean(s?.draft || s?.html_content || (s?.summarized_articles?.length ?? 0) > 0);
  });

  ngOnInit(): void {
    this.checkHealth();
    this.loadEditions();
  }

  ngOnDestroy(): void {
    this.stopTimer();
    this.abortController?.abort();
  }

  switchNav(view: NavView): void {
    this.navView.set(view);
    if (view === 'editions') {
      this.loadEditions();
    }
  }

  checkHealth(): void {
    this.api.health().subscribe({
      next: (info) => {
        this.health.set(info);
        this.backendOffline.set(false);
        this.maxRevisions.set(info.default_max_revisions);
      },
      error: () => {
        this.backendOffline.set(true);
      },
    });
  }

  loadEditions(): void {
    this.editionsLoading.set(true);
    this.api.listEditions().subscribe({
      next: (list) => {
        this.editions.set(list);
        this.editionsLoading.set(false);
      },
      error: () => {
        this.editionsLoading.set(false);
      },
    });
  }

  openSavedEdition(edition: EditionSummary): void {
    this.selectedEditionId.set(edition.id);
    this.api.getEdition(edition.id).subscribe({
      next: (detail) => {
        this.liveState.set({
          status: 'sent',
          draft: {
            subject: detail.delivery.subject,
            preheader: detail.delivery.preheader,
            title: detail.delivery.subject,
            intro: '',
            trend_synthesis: '',
            sign_off: '',
          },
          html_content: detail.html_content,
          markdown_content: detail.markdown_content,
          delivery: detail.delivery,
          summarized_articles: [],
        });
        this.rawHtmlMode.set(true);
        this.previewTab.set('preview');
        this.navView.set('workspace');
      },
      error: () => {
        this.error.set('Could not load that saved edition.');
      },
    });
  }

  applyPreset(prompt: string): void {
    this.goal.set(prompt);
  }

  setMode(nextMode: 'autonomous' | 'hitl'): void {
    this.mode.set(nextMode);
    if (!this.hasStarted()) {
      this.nodeStatuses.set(this.initialNodeStatuses(nextMode));
    }
  }

  nodeStatus(id: PipelineNodeId): NodeVisualStatus {
    return this.nodeStatuses()[id];
  }

  nodeBadge(id: PipelineNodeId): string {
    const custom = this.nodeBadges()[id];
    if (custom) return custom;
    const status = this.nodeStatuses()[id];
    if (status === 'active') return 'Working…';
    if (status === 'revising') return 'Rewriting…';
    if (status === 'paused') return 'Waiting';
    if (id === 'human_review' && status === 'skipped') return '';
    return '';
  }

  stepSubtitle(step: PipelineStepDef): string {
    if (step.id === 'human_review' && this.nodeStatuses()[step.id] === 'skipped') {
      return 'Skipped';
    }
    return step.subtitle;
  }

  async runAgent(): Promise<void> {
    const trimmedGoal = this.goal().trim();
    if (!trimmedGoal) {
      this.error.set('Please enter an editorial brief before running the agent.');
      return;
    }

    this.abortController?.abort();
    this.abortController = new AbortController();

    this.error.set('');
    this.feedback.set('');
    this.rawHtmlMode.set(false);
    this.selectedEditionId.set(null);
    this.hasStarted.set(true);
    this.running.set(true);
    this.awaitingApproval.set(false);
    this.threadId.set(null);
    this.liveState.set(null);
    this.liveTrace.set([]);
    this.nodeBadges.set({});
    this.loopBackActive.set(false);
    this.loopKind.set('');
    this.loopCount.set(0);
    this.nodeStatuses.set(this.initialNodeStatuses(this.mode()));
    this.activeNode.set('plan');
    this.setNodeStatus('plan', 'active');
    this.previewTab.set('preview');
    this.startTimer();

    try {
      await this.api.streamRun(
        trimmedGoal,
        this.mode(),
        this.maxRevisions(),
        {
          onStart: (ev) => {
            this.threadId.set(ev.thread_id);
            if (ev.next_node) {
              this.activeNode.set(ev.next_node);
              this.setNodeStatus(ev.next_node, 'active');
            }
          },
          onStep: (ev) =>
            this.handleStepEvent(
              ev.node,
              ev.next_node,
              ev.loop_back,
              ev.loop_kind || '',
              ev.badge,
              ev.state,
            ),
          onComplete: (res) => this.handleCompleteEvent(res),
          onError: (message) => {
            this.error.set(message);
            this.running.set(false);
            this.activeNode.set(null);
            this.loopBackActive.set(false);
            this.stopTimer();
          },
        },
        this.abortController.signal,
      );
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        this.error.set('Could not connect to the FastAPI backend on port 8000.');
        this.running.set(false);
        this.activeNode.set(null);
        this.stopTimer();
      }
    }
  }

  async resume(decision: 'approve' | 'revise' | 'cancel'): Promise<void> {
    const tid = this.threadId();
    if (!tid) return;

    const note = this.feedback().trim();
    if (decision === 'revise' && !note) {
      this.error.set('Add editor notes before requesting revisions.');
      return;
    }

    this.abortController?.abort();
    this.abortController = new AbortController();

    this.error.set('');
    this.awaitingApproval.set(false);
    this.running.set(true);
    this.startTimer(false);

    if (decision === 'revise') {
      this.setNodeStatus('human_review', 'done');
      this.setNodeBadge('human_review', 'Revise');
      this.setNodeStatus('write', 'revising');
      this.setNodeStatus('review', 'idle');
      this.activeNode.set('write');
      this.loopBackActive.set(true);
      this.loopKind.set('rewrite');
      this.loopCount.update((n) => n + 1);
    } else if (decision === 'approve') {
      this.setNodeStatus('human_review', 'done');
      this.setNodeBadge('human_review', 'Approved');
      this.setNodeStatus('send', 'active');
      this.activeNode.set('send');
      this.loopBackActive.set(false);
    } else {
      this.setNodeStatus('human_review', 'skipped');
      this.setNodeBadge('human_review', 'Cancelled');
      this.setNodeStatus('send', 'skipped');
      this.activeNode.set(null);
    }

    try {
      await this.api.streamResume(
        tid,
        decision,
        note,
        {
          onStep: (ev) =>
            this.handleStepEvent(
              ev.node,
              ev.next_node,
              ev.loop_back,
              ev.loop_kind || '',
              ev.badge,
              ev.state,
            ),
          onComplete: (res) => this.handleCompleteEvent(res),
          onError: (message) => {
            this.error.set(message);
            this.running.set(false);
            this.activeNode.set(null);
            this.loopBackActive.set(false);
            this.stopTimer();
          },
        },
        this.abortController.signal,
      );
      this.feedback.set('');
    } catch (err) {
      if ((err as Error)?.name !== 'AbortError') {
        this.error.set('Failed to resume the agent run.');
        this.running.set(false);
        this.stopTimer();
      }
    }
  }

  reset(): void {
    this.abortController?.abort();
    this.stopTimer();
    this.running.set(false);
    this.hasStarted.set(false);
    this.elapsedSec.set(0);
    this.error.set('');
    this.feedback.set('');
    this.rawHtmlMode.set(false);
    this.selectedEditionId.set(null);
    this.threadId.set(null);
    this.awaitingApproval.set(false);
    this.liveState.set(null);
    this.liveTrace.set([]);
    this.activeNode.set(null);
    this.nodeStatuses.set(this.initialNodeStatuses(this.mode()));
    this.nodeBadges.set({});
    this.loopBackActive.set(false);
    this.loopKind.set('');
    this.loopCount.set(0);
    this.previewTab.set('preview');
  }

  async copyCurrent(): Promise<void> {
    const text =
      this.previewTab() === 'markdown'
        ? (this.liveState()?.markdown_content ?? '')
        : (this.liveState()?.html_content ?? this.liveState()?.markdown_content ?? '');
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      this.copied.set(true);
      window.setTimeout(() => this.copied.set(false), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  }

  downloadCurrent(): void {
    const isMd = this.previewTab() === 'markdown';
    const content = isMd
      ? (this.liveState()?.markdown_content ?? '')
      : (this.liveState()?.html_content ?? '');
    if (!content) return;
    const blob = new Blob([content], { type: isMd ? 'text/markdown' : 'text/html' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = isMd ? 'newsletter.md' : 'newsletter.html';
    link.click();
    URL.revokeObjectURL(url);
  }

  formatDateShort(iso: string): string {
    if (!iso) return '';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
    return new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    }).format(d);
  }

  private handleStepEvent(
    node: PipelineNodeId,
    nextNode: PipelineNodeId | null,
    loopBack: boolean,
    loopKind: '' | 'reresearch' | 'rewrite',
    badge: string,
    state: AgentState,
  ): void {
    this.liveState.set(state);
    this.liveTrace.set(state.trace ?? []);
    this.setNodeStatus(node, 'done');
    this.setNodeBadge(node, badge);

    if (node === 'review' && nextNode === 'send' && this.mode() === 'autonomous') {
      this.setNodeStatus('human_review', 'skipped');
    }

    if (loopBack && nextNode === 'research') {
      this.loopBackActive.set(true);
      this.loopKind.set('reresearch');
      this.loopCount.update((c) => c + 1);
      this.setNodeStatus('research', 'revising');
      this.setNodeStatus('summarize', 'idle');
      this.setNodeStatus('write', 'idle');
      this.setNodeStatus('review', 'idle');
      this.activeNode.set('research');
      return;
    }

    if (loopBack && nextNode === 'write') {
      this.loopBackActive.set(true);
      this.loopKind.set('rewrite');
      this.loopCount.update((c) => c + 1);
      this.setNodeStatus('write', 'revising');
      this.activeNode.set('write');
      return;
    }

    if (node === 'write') {
      this.loopBackActive.set(false);
      this.setNodeStatus('review', 'active');
      this.activeNode.set('review');
      return;
    }

    if (node === 'research' && nextNode === 'summarize') {
      this.loopBackActive.set(false);
      this.setNodeStatus('summarize', 'active');
      this.activeNode.set('summarize');
      return;
    }

    if (nextNode === 'human_review' && this.mode() === 'hitl') {
      this.setNodeStatus('human_review', 'paused');
      this.activeNode.set('human_review');
      return;
    }

    if (nextNode) {
      this.setNodeStatus(nextNode, 'active');
      this.activeNode.set(nextNode);
    }
  }

  private handleCompleteEvent(res: AgentRunResponse): void {
    this.threadId.set(res.thread_id);
    this.liveState.set(res.state);
    this.liveTrace.set(res.state.trace ?? []);
    this.awaitingApproval.set(res.awaiting_approval);
    this.running.set(false);
    this.loopBackActive.set(false);
    this.stopTimer();

    if (res.awaiting_approval) {
      this.setNodeStatus('human_review', 'paused');
      this.setNodeBadge('human_review', 'Awaiting');
      this.activeNode.set('human_review');
    } else if (res.state.status === 'cancelled') {
      this.activeNode.set(null);
    } else if (
      res.state.status === 'insufficient_articles' ||
      res.state.status === 'research_empty'
    ) {
      this.activeNode.set(null);
      const topic = res.state.plan?.topic || this.goal();
      this.error.set(
        `Could not find enough relevant recent articles for "${topic}". No unrelated fallback articles were substituted.`,
      );
    } else {
      this.activeNode.set(null);
      this.setNodeBadge('send', 'Saved locally');
      this.loadEditions();
    }
  }

  private initialNodeStatuses(
    mode: 'autonomous' | 'hitl' = 'autonomous',
  ): Record<PipelineNodeId, NodeVisualStatus> {
    return {
      plan: 'idle',
      research: 'idle',
      summarize: 'idle',
      write: 'idle',
      review: 'idle',
      human_review: mode === 'autonomous' ? 'skipped' : 'idle',
      send: 'idle',
    };
  }

  private setNodeStatus(node: PipelineNodeId, status: NodeVisualStatus): void {
    this.nodeStatuses.update((prev) => ({ ...prev, [node]: status }));
  }

  private setNodeBadge(node: PipelineNodeId, label: string): void {
    this.nodeBadges.update((prev) => ({ ...prev, [node]: label }));
  }

  private startTimer(reset = true): void {
    this.stopTimer();
    if (reset) {
      this.elapsedSec.set(0);
      this.startedAt = Date.now();
    } else {
      this.startedAt = Date.now() - this.elapsedSec() * 1000;
    }
    this.timerHandle = window.setInterval(() => {
      this.elapsedSec.set(Math.floor((Date.now() - this.startedAt) / 1000));
    }, 500);
  }

  private stopTimer(): void {
    if (this.timerHandle !== null) {
      window.clearInterval(this.timerHandle);
      this.timerHandle = null;
    }
  }
}
