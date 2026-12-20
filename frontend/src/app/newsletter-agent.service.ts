import { HttpClient } from '@angular/common/http';
import { inject, Injectable } from '@angular/core';
import { Observable } from 'rxjs';
import {
  AgentRunResponse,
  EditionDetail,
  EditionSummary,
  HealthResponse,
  StreamHandlers,
} from './models';

@Injectable({
  providedIn: 'root',
})
export class NewsletterAgentService {
  private readonly http = inject(HttpClient);
  private readonly apiBase = 'http://localhost:8000/api';

  health(): Observable<HealthResponse> {
    return this.http.get<HealthResponse>(`${this.apiBase}/health`);
  }

  listEditions(): Observable<EditionSummary[]> {
    return this.http.get<EditionSummary[]>(`${this.apiBase}/editions`);
  }

  getEdition(id: string): Observable<EditionDetail> {
    return this.http.get<EditionDetail>(`${this.apiBase}/editions/${encodeURIComponent(id)}`);
  }

  async streamRun(
    goal: string,
    mode: 'autonomous' | 'hitl',
    maxRevisions: number,
    handlers: StreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    await this.consumeSse(
      `${this.apiBase}/run/stream`,
      { goal, mode, max_revisions: maxRevisions },
      handlers,
      signal,
    );
  }

  async streamResume(
    threadId: string,
    decision: 'approve' | 'revise' | 'cancel',
    feedback: string,
    handlers: StreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    await this.consumeSse(
      `${this.apiBase}/resume/stream`,
      { thread_id: threadId, decision, feedback },
      handlers,
      signal,
    );
  }

  private async consumeSse(
    url: string,
    body: Record<string, unknown>,
    handlers: StreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal,
    });

    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const err = (await response.json()) as { detail?: string };
        if (err.detail) detail = err.detail;
      } catch {
        // Fallback to status text
      }
      handlers.onError?.(detail);
      return;
    }

    const reader = response.body?.getReader();
    if (!reader) {
      handlers.onError?.('Streaming is not supported in this browser.');
      return;
    }

    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');

      let boundary = buffer.indexOf('\n\n');
      while (boundary !== -1) {
        const rawBlock = buffer.slice(0, boundary).trim();
        buffer = buffer.slice(boundary + 2);
        this.dispatchBlock(rawBlock, handlers);
        boundary = buffer.indexOf('\n\n');
      }
    }

    if (buffer.trim()) {
      this.dispatchBlock(buffer.trim(), handlers);
    }
  }

  private dispatchBlock(block: string, handlers: StreamHandlers): void {
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of block.split('\n')) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (!dataLines.length) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }

    if (eventName === 'start') {
      handlers.onStart?.(parsed as Parameters<NonNullable<StreamHandlers['onStart']>>[0]);
    } else if (eventName === 'step') {
      handlers.onStep?.(parsed as Parameters<NonNullable<StreamHandlers['onStep']>>[0]);
    } else if (eventName === 'complete') {
      handlers.onComplete?.(parsed as AgentRunResponse);
    } else if (eventName === 'error') {
      const errObj = parsed as { message?: string };
      handlers.onError?.(errObj.message || 'Agent execution failed.');
    }
  }
}
