//! Hunk 境界で構文状態と行の対応付けがともに独立する。先頭画面の計算後に
//! 未処理の範囲だけを分割し、全区間が収まった時だけ元の順にまとめて採用する。

use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::*;

// 96 MiB の作業領域を 1 worker あたり 6 MiB を目安に分ける。単一 hunk の分割時は親も両側の
// 構文状態を保持し、W 切替時は前回の結果を保持するので並列数を抑える。
const MAX_WORKERS: usize = 16;
const MAX_LINE_WORKERS: usize = 12;
const MAX_REUSE_WORKERS: usize = 8;
const MIN_LINES_PER_WORKER: usize = 192;

struct Part {
    lines: Vec<DecorationEntry>,
    has_change_pairs: bool,
    lease: DerivedMemoryLease,
}

pub(super) fn start_line(context: &DecorationContext<'_>, scope: &DecorationScope) -> Option<u64> {
    // 追記中の全体 snapshot は短時間で置き換わる。Direct の閉じた file 範囲は
    // EOF 前でも入力待ちにならないため、完成した document と同じように扱う。
    let lines = match &scope.line_range {
        Some(range) => range.len(),
        None if context.document.is_complete() => context.document.line_count(),
        None => return None,
    };
    (lines >= 2 * MIN_LINES_PER_WORKER
        && scope.priority_hunk.is_none()
        && scope.budget == DERIVED_RESULT_BUDGET_BYTES
        && matches!(context.syntax, SyntaxAvailability::Ready(_)))
    .then(|| {
        context
            .preview
            .map_or(0, |preview| preview.through.get() + 1)
    })
}

fn partitions(
    document: &DocumentSnapshot,
    initial: StoredHunk,
    hunk_end: u64,
    end: u64,
    groups: usize,
) -> Result<Vec<ScopedStructureCursor>, DecorationComputeError> {
    let mut reader = StructureMetadataReader::new();
    let snapshot = document.structure();
    let first = initial.id.get();
    let start = initial.span.start.get();
    // 小さい hunk が密集した区間は先頭の継続判定が支配的になる。本文に加えて
    // 先読み上限の半分を hunk ごとの固定コストとして見積もる。
    let weight =
        |id, line| (line - start) + (id - first) * (MAX_CONTINUATION_INFERENCE_LINES as u64 / 2);
    let total = weight(hunk_end, end);
    let mut parts = Vec::with_capacity(groups);
    let mut first_hunk = first;
    let mut first_line = start;
    for index in 1..=groups {
        let target = total * index as u64 / groups as u64;
        let mut low = first_hunk;
        let mut high = hunk_end;
        let mut last_line = end;
        while low < high {
            let mid = low + (high - low) / 2;
            let Some(hunk) = reader.read_hunk(snapshot, HunkId::new(mid))? else {
                return Ok(Vec::new());
            };
            let line = hunk.span.start.get();
            if weight(mid, line) < target {
                low = mid + 1;
            } else {
                high = mid;
                last_line = line;
            }
        }
        if low != first_hunk {
            let range = first_line as usize..last_line as usize;
            let mut cursor = ScopedStructureCursor::new(document, Some(&range), &mut reader)?;
            cursor.hunks = first_hunk..low;
            parts.push(cursor);
            first_hunk = low;
            first_line = last_line;
        }
    }
    Ok(parts)
}

pub(super) fn decorate_tail(
    builder: &mut DecorationBuilder<'_>,
    context: DecorationContext<'_>,
    cursor: &ScopedStructureCursor,
    initial: StoredHunk,
) -> Result<bool, DecorationComputeError> {
    let document = context.document;
    let counts = document.structure().visible_counts()?;
    let (hunk_end, end) = if cursor.files.end == counts.files {
        (counts.hunks, document.line_count() as u64)
    } else {
        // compute_range の対象は指定行と交差する file 全体。行範囲の終端が hunk の
        // 途中でも、最後の file の後ろだけを除外する。
        let Some(last) = StructureMetadataReader::new()
            .read_file(document.structure(), FileId::new(cursor.files.end - 1))?
        else {
            return Ok(false);
        };
        (
            last.hunks.end_exclusive(),
            last.span
                .end_exclusive
                .unwrap_or(document.line_count() as u64),
        )
    };
    let lines = (end - initial.span.start.get()) as usize;
    if lines < 2 * MIN_LINES_PER_WORKER || hunk_end - initial.id.get() < 2 {
        return Ok(false);
    }
    // W 切替では表示中の hunk の行内差分まで確定している。画面側が先行結果を
    // 適用すると前回の Applied が解放されるため、残りの構文色を先に親で保持する。
    let previous = builder.previous.as_ref().and_then(|prior| {
        prior.acquire(
            context.ledger,
            DerivedMemoryPool::DecorationWorkspace,
            context.whitespace,
        )
    });
    if previous.is_some()
        && let Some(preview) = context.preview
        && let Some(result) = builder.preview()
    {
        (preview.publish)(result);
    }
    let context = DecorationContext {
        syntax: previous
            .as_ref()
            .map_or(context.syntax, |set| SyntaxAvailability::Reused(&set.data)),
        ..context
    };
    let max_workers = if previous.is_some() {
        MAX_REUSE_WORKERS
    } else {
        MAX_WORKERS
    };
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(max_workers)
        .min(lines / MIN_LINES_PER_WORKER);
    if workers == 1 {
        return Ok(false);
    }
    // 正規表現の評価時間は同じ行数でも大きく違う。構文の初回計算だけは
    // 区間を小さくし、早く終えた worker へ未処理の区間を順次渡す。
    let groups = if previous.is_some() {
        workers
    } else {
        (4 * workers).min(lines / MIN_LINES_PER_WORKER)
    };
    let parts = partitions(document, initial, hunk_end, end, groups)?;
    combine(builder, context, parts, workers, |cursor, input, budget| {
        let scope = DecorationScope {
            structure_cursor: Some(cursor),
            budget,
            pool: DerivedMemoryPool::NextDecoration,
            priority_hunk: None,
            line_range: None,
        };
        DecorationSet::compute_internal(input, scope, None)
            .ok()
            .flatten()
    })
}

/// 最終 hunk で同じ種類の行が続く部分だけを、同じ seed から分割して解析する。
/// 末尾以外の全区間で終了状態が seed と一致した時だけ連結する。境界をまたぐ
/// コメントや文字列、追加と削除が混在する場合は通常走査で読み直す。
pub(super) struct LinePlan {
    range: Range<u64>,
    checkpoint: u64,
    initial_bytes: usize,
    tried_blocks: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Cut {
    Uniform,
    BlockEnd,
}

impl LinePlan {
    pub(super) fn new(
        builder: &DecorationBuilder<'_>,
        context: &DecorationContext<'_>,
        hunk: StoredHunk,
        range: &Range<u64>,
    ) -> Result<Option<Self>, DecorationComputeError> {
        let checkpoint = (range.start + MAX_CONTINUATION_INFERENCE_LINES as u64)
            .max(context.preview.map_or(0, |preview| preview.through.get()));
        if range.end.saturating_sub(checkpoint + 1) < (2 * MIN_LINES_PER_WORKER) as u64
            || builder.budget != DERIVED_RESULT_BUDGET_BYTES
            || !context.document.is_complete()
            || hunk.id.get() + 1 != context.document.structure().visible_counts()?.hunks
        {
            return Ok(None);
        }
        Ok(Some(Self {
            range: range.clone(),
            checkpoint,
            initial_bytes: builder.lease.bytes(),
            tried_blocks: false,
        }))
    }

    pub(super) fn boundary(&mut self, id: u64, content: &str) -> Option<Cut> {
        // インデントのない閉じ括弧は分割位置のヒントにだけ使う。
        // 失敗した区間を後続の閉じ括弧ごとに何度も先読みしない。
        if !self.tried_blocks && id >= self.checkpoint && content == "}" {
            self.tried_blocks = true;
            Some(Cut::BlockEnd)
        } else if id == self.checkpoint {
            Some(Cut::Uniform)
        } else {
            None
        }
    }

    pub(super) fn decorate(
        &self,
        builder: &mut DecorationBuilder<'_>,
        context: DecorationContext<'_>,
        line: DocumentLineMetadata,
        session: &SyntaxSession<'_>,
        cache: &SyntaxCache<'_>,
        cut: Cut,
    ) -> Result<bool, DecorationComputeError> {
        let start = line.id.get() + 1;
        let lines = start..self.range.end;
        let len = (lines.end - lines.start) as usize;
        if len < 2 * MIN_LINES_PER_WORKER {
            return Ok(false);
        }
        // 最初の行群の使用量から、全区間を採用できない見込みなら先行計算を避ける。
        let scanned = (start - self.range.start) as usize;
        let average = (builder.lease.bytes() - self.initial_bytes) / scanned;
        if average > (builder.budget - builder.lease.bytes()) / len {
            return Ok(false);
        }
        let seed = match cut {
            Cut::Uniform => session.repeated_state(cache, builder.ledger),
            Cut::BlockEnd => session.seed("", builder.ledger),
        };
        let Some(seed) = seed else {
            return Ok(false);
        };
        let count = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_LINE_WORKERS)
            .min(len / MIN_LINES_PER_WORKER);
        let boundary = |i: usize| lines.start + (len as u64 * i as u64 / count as u64);
        let parts = match cut {
            Cut::Uniform => (0..count).map(|i| boundary(i)..boundary(i + 1)).collect(),
            Cut::BlockEnd => {
                let Some(parts) =
                    block_partitions(context, line, lines.clone(), (1..count).map(boundary))
                else {
                    return Ok(false);
                };
                parts
            }
        };
        combine(
            builder,
            context,
            parts,
            count,
            |span: Range<u64>, input, budget| {
                let ledger = input.ledger;
                let mut local = DecorationBuilder::new(
                    input.document.revision(),
                    input.whitespace,
                    ledger,
                    DerivedMemoryPool::NextDecoration,
                    budget,
                )
                .ok()?;
                let mut readers = DecorationReaders::new(ledger).ok()?;
                let mut session = seed.reproduce(ledger)?;
                let mut cache = SyntaxCache::new(ledger);
                let check = span.end != lines.end;
                for id in span {
                    if (input.cancelled)() {
                        return None;
                    }
                    let prepared = readers
                        .metadata
                        .prepare(input.document, LineId::new(id))
                        .ok()??;
                    let metadata = prepared.metadata();
                    if metadata.hunk_id != line.hunk_id || !is_source(metadata.kind) {
                        continue;
                    }
                    if metadata.kind != line.kind
                        || metadata.display_len.exceeds(MAX_CACHED_DISPLAY_BYTES)
                    {
                        return None;
                    }
                    let BoundedTextRead::Available { text, .. } =
                        readers.read_syntax(&prepared, input.cancelled).ok()?
                    else {
                        return None;
                    };
                    let highlighted = session
                        .highlight_line_with_budget(
                            text.get(1..).unwrap_or_default(),
                            ledger,
                            cache.as_mut(),
                        )
                        .ok()??;
                    if !local.add_syntax(metadata.id, text.len(), highlighted) {
                        return None;
                    }
                }
                if check && !seed.matches(&session, ledger) {
                    return None;
                }
                Some(local.finish())
            },
        )
    }
}

fn block_partitions(
    context: DecorationContext<'_>,
    line: DocumentLineMetadata,
    lines: Range<u64>,
    targets: impl Iterator<Item = u64>,
) -> Option<Vec<Range<u64>>> {
    let radius = MIN_LINES_PER_WORKER as u64 / 2;
    let mut readers = DecorationReaders::new(context.ledger).ok()?;
    let mut parts = Vec::with_capacity(MAX_LINE_WORKERS);
    let mut first = lines.start;
    for target in targets {
        let window = (target - radius).max(first + radius)..target + radius;
        for id in window {
            if (context.cancelled)() {
                return None;
            }
            let prepared = readers
                .metadata
                .prepare(context.document, LineId::new(id))
                .ok()??;
            let meta = prepared.metadata();
            if meta.display_len.exact() != Some(2)
                || meta.kind != line.kind
                || meta.hunk_id != line.hunk_id
            {
                continue;
            }
            if let BoundedTextRead::Available { text, .. } =
                readers.read_syntax(&prepared, context.cancelled).ok()?
                && text.get(1..) == Some("}")
            {
                parts.push(first..id + 1);
                first = id + 1;
                break;
            }
        }
    }
    parts.push(first..lines.end);
    Some(parts)
}

fn combine<T: Clone + Sync>(
    builder: &mut DecorationBuilder<'_>,
    context: DecorationContext<'_>,
    parts: Vec<T>,
    workers: usize,
    compute: impl Fn(T, DecorationContext<'_>, usize) -> Option<BudgetedDecorationSet> + Sync,
) -> Result<bool, DecorationComputeError> {
    let document = context.document;
    let count = parts.len().min(workers);
    if count < 2 {
        return Ok(false);
    }

    // 子の lease は親で先に押さえた空き領域の内訳で、独立した partition 間では
    // mutex を共有しない。
    let pool = DerivedMemoryPool::DecorationWorkspace;
    let available = context.ledger.workspace_available();
    let remaining = builder.budget - builder.lease.bytes();
    if available < pool.limit_bytes() / 2 {
        return Ok(false);
    }
    let Ok(workspace) = context.ledger.reserve(pool, available) else {
        return Ok(false);
    };
    let Ok(mut output) = context.ledger.reserve(builder.lease.pool(), remaining) else {
        return Ok(false);
    };
    let failed = AtomicBool::new(false);
    let cancelled = || failed.load(Ordering::Relaxed) || (context.cancelled)();
    let next = AtomicUsize::new(count);
    let run = |first: usize| {
        let ledger = DerivedMemoryLedger::for_workspace_partition(&workspace, count);
        let input = DecorationContext {
            document,
            theme: context.theme,
            whitespace: context.whitespace,
            syntax: context.syntax,
            ledger: &ledger,
            cancelled: &cancelled,
            preview: None,
        };
        let mut ready = Vec::new();
        let mut budget = remaining / count;
        let mut index = first;
        while let Some(cursor) = parts.get(index) {
            let result = compute(cursor.clone(), input, budget);
            if ledger.workspace_exhausted()
                || result
                    .as_ref()
                    .is_none_or(|set| set.is_truncated() || set.warning().is_some())
            {
                // 予算や推定結果が変わった可能性がある。途中の結果は使わず、
                // 親の予算で元の順に読み直して警告と省略位置を決める。
                failed.store(true, Ordering::Relaxed);
                return None;
            }
            let result = result?;
            budget -= result.lease.bytes();
            ready.push((
                index,
                Part {
                    lines: Arc::into_inner(result.set.data)?.lines,
                    has_change_pairs: result.has_change_pairs,
                    lease: result.lease,
                },
            ));
            index = next.fetch_add(1, Ordering::Relaxed);
        }
        Some(ready)
    };
    let Some(mut results) = thread::scope(|threads| {
        let mut jobs = Vec::with_capacity(count);
        let run = &run;
        for first in 0..count {
            let handle = thread::Builder::new()
                .spawn_scoped(threads, move || run(first))
                .ok()?;
            jobs.push(handle);
        }
        let mut results = Vec::with_capacity(parts.len());
        for job in jobs {
            results.extend(
                job.join()
                    .unwrap_or_else(|error| std::panic::resume_unwind(error))?,
            );
        }
        Some(results)
    }) else {
        return Ok(false);
    };
    results.sort_unstable_by_key(|(index, _)| *index);
    let bytes = results.iter().map(|(_, part)| part.lease.bytes()).sum();
    let count = builder.set.lines.len()
        + results
            .iter()
            .map(|(_, part)| part.lines.len())
            .sum::<usize>();
    // 作業用の連結先と移動元の Vec が共存する。連結で capacity が変わる場合は
    // 分割前と同じ課金を保証できないため、builder に触れる前に直列走査へ戻す。
    let mut lines = Vec::new();
    if count * size_of::<DecorationEntry>() > workspace.bytes()
        || builder.set.lines.len() != builder.set.lines.capacity()
        || results
            .iter()
            .any(|(_, part)| part.lines.len() != part.lines.capacity())
        || lines.try_reserve_exact(count).is_err()
        || lines.capacity() != count
    {
        return Ok(false);
    }
    context
        .ledger
        .transfer(&mut output, &mut builder.lease, bytes)?;
    lines.append(&mut builder.set.lines);
    for (_, result) in results {
        builder.has_change_pairs |= result.has_change_pairs;
        lines.extend(result.lines);
    }
    builder.set.lines = lines;
    Ok(true)
}
