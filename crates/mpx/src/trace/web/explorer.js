(function () {
    const { copyButton, enhanceControls } = window.mpxUI;
    // =========================================================================
    // Safe DOM-based Markdown & Collapsible JSON Tree Enhancers
    // =========================================================================
    function appendInlineMarkdown(parent, text) {
        const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g;
        let last = 0;
        let match;
        while ((match = pattern.exec(text)) !== null) {
            if (match.index > last) {
                parent.append(document.createTextNode(text.slice(last, match.index)));
            }
            const token = match[0];
            if (token.startsWith('`')) {
                const code = document.createElement('code');
                code.textContent = token.slice(1, -1);
                parent.append(code);
            } else if (token.startsWith('**')) {
                const strong = document.createElement('strong');
                strong.textContent = token.slice(2, -2);
                parent.append(strong);
            } else {
                const em = document.createElement('em');
                em.textContent = token.slice(1, -1);
                parent.append(em);
            }
            last = match.index + token.length;
        }
        if (last < text.length) {
            parent.append(document.createTextNode(text.slice(last)));
        }
    }

    function renderMarkdownBlock(raw) {
        const frag = document.createDocumentFragment();
        const lines = raw.replace(/\r\n/g, '\n').split('\n');
        let i = 0;
        while (i < lines.length) {
            const line = lines[i];
            const fence = line.match(/^```(\S*)\s*$/);
            if (fence) {
                const lang = fence[1] || 'text';
                const codeLines = [];
                i += 1;
                while (i < lines.length && !lines[i].startsWith('```')) {
                    codeLines.push(lines[i]);
                    i += 1;
                }
                i += 1;
                const wrap = document.createElement('div');
                wrap.className = 'md-code-wrap';
                const head = document.createElement('div');
                head.className = 'md-code-head';
                const langEl = document.createElement('span');
                langEl.textContent = lang;
                head.append(langEl, copyButton());
                const pre = document.createElement('pre');
                const code = document.createElement('code');
                code.textContent = codeLines.join('\n');
                pre.append(code);
                wrap.append(head, pre);
                frag.append(wrap);
                continue;
            }
            if (!line.trim()) {
                i += 1;
                continue;
            }
            const heading = line.match(/^(#{1,4})\s+(.+)$/);
            if (heading) {
                const h = document.createElement(`h${heading[1].length}`);
                appendInlineMarkdown(h, heading[2]);
                frag.append(h);
                i += 1;
                continue;
            }
            if (line.startsWith('> ')) {
                const bq = document.createElement('blockquote');
                const quoteLines = [];
                while (i < lines.length && lines[i].startsWith('> ')) {
                    quoteLines.push(lines[i].slice(2));
                    i += 1;
                }
                appendInlineMarkdown(bq, quoteLines.join('\n'));
                frag.append(bq);
                continue;
            }
            if (/^\s*[-*]\s+/.test(line)) {
                const ul = document.createElement('ul');
                while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
                    const li = document.createElement('li');
                    appendInlineMarkdown(li, lines[i].replace(/^\s*[-*]\s+/, ''));
                    ul.append(li);
                    i += 1;
                }
                frag.append(ul);
                continue;
            }
            if (/^\s*\d+\.\s+/.test(line)) {
                const ol = document.createElement('ol');
                while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
                    const li = document.createElement('li');
                    appendInlineMarkdown(li, lines[i].replace(/^\s*\d+\.\s+/, ''));
                    ol.append(li);
                    i += 1;
                }
                frag.append(ol);
                continue;
            }
            // Always consume the unmatched line, even for incomplete block markers.
            const paraLines = [line];
            i += 1;
            while (
                i < lines.length &&
                lines[i].trim() &&
                !/^```(\S*)\s*$/.test(lines[i]) &&
                !/^#{1,4}\s+/.test(lines[i]) &&
                !lines[i].startsWith('> ') &&
                !/^\s*[-*]\s+/.test(lines[i]) &&
                !/^\s*\d+\.\s+/.test(lines[i])
            ) {
                paraLines.push(lines[i]);
                i += 1;
            }
            const p = document.createElement('p');
            appendInlineMarkdown(p, paraLines.join('\n'));
            frag.append(p);
        }
        return frag;
    }

    function enhanceMarkdown(root) {
        for (const preview of root.querySelectorAll('.x-prompt:has([data-markdown]) .x-preview')) {
            const text = preview.textContent;
            if (preview.childElementCount || !/[`*]/.test(text) || text.includes('```')) continue;
            preview.replaceChildren();
            appendInlineMarkdown(preview, text);
        }
        for (const el of root.querySelectorAll('[data-markdown="true"]')) {
            if (el.dataset.mdDone || el.closest('details:not([open])')) continue;
            const raw = el.textContent || '';
            if (!raw.trim()) continue;
            el.dataset.mdDone = 'true';
            el.className = 'md-content';
            el.replaceChildren(renderMarkdownBlock(raw));
        }
    }

    class JsonNumber {
        constructor(source) { this.source = source; }
    }

    function preserveNumber(key, value, context) {
        if (typeof value !== 'number') return value;
        if (context?.source) return new JsonNumber(context.source);
        // Older engines lack token sources. Keep the raw preview for unsafe values.
        if (!Number.isSafeInteger(value) || Object.is(value, -0)) throw new RangeError();
        return value;
    }

    function element(tag, className, text) {
        const el = document.createElement(tag);
        el.className = className;
        if (text !== undefined) el.textContent = text;
        return el;
    }

    function isContainer(value) {
        return value !== null && typeof value === 'object' && !(value instanceof JsonNumber);
    }

    function literal(value) {
        return value instanceof JsonNumber ? value.source : JSON.stringify(value);
    }

    function jsonValue(value) {
        const text = literal(value);
        if (value === null) return element('span', 'json-null', text);
        if (typeof value === 'boolean') return element('span', 'json-bool', text);
        if (typeof value !== 'string') return element('span', 'json-num', text);
        if (text.length <= 160 && !value.includes('\n')) return element('span', 'json-str', text);

        const details = element('details', 'json-string');
        const summary = element('summary', '');
        summary.append(element('span', 'json-str', text.length > 102 ? text.slice(1, 101) + '…' : text.slice(1, -1)),
            element('span', 'json-meta', value.length.toLocaleString() + ' chars'));
        details.append(summary, element('div', 'json-full', value));
        return details;
    }

    function jsonLabel(value, size = Object.keys(value).length) {
        const unit = Array.isArray(value) ? 'item' : 'key';
        return size.toLocaleString() + ' ' + unit + (size === 1 ? '' : 's');
    }

    function jsonKey(name) {
        return /^[a-zA-Z_$][\w$]*$/.test(name) ? name : JSON.stringify(name);
    }

    function appendPage(parent, size, render, start = 0) {
        const end = Math.min(size, start + 50);
        const page = document.createDocumentFragment();
        for (let i = start; i < end; i++) page.append(render(i));
        if (end < size) {
            const more = element('button', 'json-more', `Show ${Math.min(size - end, 50)} more · ${size - end} left`);
            more.type = 'button';
            more.onclick = () => {
                more.remove();
                appendPage(parent, size, render, end);
            };
            page.append(more);
        }
        parent.append(page);
    }

    function jsonNode(value, key = null, depth = 0) {
        const row = element('div', 'json-row');
        if (typeof key === 'number') row.append(element('span', 'json-index', `[${key}]`));
        else if (key !== null) row.append(element('span', 'json-key', jsonKey(key)));
        if (!isContainer(value)) {
            row.classList.add('json-leaf');
            row.append(jsonValue(value));
            return row;
        }

        const array = Array.isArray(value);
        const keys = array ? null : Object.keys(value);
        const size = array ? value.length : keys.length;
        if (key === null) row.append(element('span', 'json-root', array ? 'Array' : 'Object'));
        if (!size) {
            row.classList.add('json-leaf');
            row.append(element('span', 'json-empty', array ? '[]' : '{}'));
            return row;
        }

        const details = element('details', 'json-branch');
        const summary = element('summary', '');
        if (!array && key !== null) {
            const hint = [value.role, value.name, value.type, value.model].find(v => typeof v === 'string' && v);
            if (hint) row.append(element('span', 'json-hint', hint.slice(0, 80)));
            const preview = value.content ?? value.text;
            if (typeof preview === 'string' && preview) {
                row.append(element('span', 'json-snippet', preview.slice(0, 120)));
            }
        }
        row.append(element('span', 'json-meta', jsonLabel(value, size)));
        summary.append(row);
        details.append(summary);

        // Render wide arrays in pages and defer closed branches until first use.
        function populate() {
            appendPage(details, size, index => {
                const child = array ? index : keys[index];
                return jsonNode(value[child], child, depth + 1);
            });
        }
        details.open = depth === 0 || (depth === 1 && size <= 12);
        if (details.open) populate();
        else details.addEventListener('toggle', populate, { once: true });
        return details;
    }

    function literalPattern(term) {
        const query = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        return new RegExp(query, 'iu');
    }

    function highlight(parent, text, pattern) {
        const hit = pattern.exec(text);
        if (!hit) {
            parent.textContent = text.slice(0, 160) + (text.length > 160 ? '…' : '');
            return false;
        }
        const start = Math.max(0, hit.index - 48);
        const end = hit.index + hit[0].length;
        parent.append((start ? '…' : '') + text.slice(start, hit.index),
            element('mark', '', hit[0]), text.slice(end, end + 100) + (end + 100 < text.length ? '…' : ''));
        return true;
    }

    function previewMatches(panel, term) {
        const pattern = literalPattern(term);
        const bodies = '.x-prompt .x-step-text, .x-reasoning-body, .x-action-io pre, .x-compaction-box .x-step-text';
        for (const body of panel.querySelectorAll(bodies)) {
            const summary = body.closest('details').querySelector('summary');
            if (summary.querySelector('mark')) continue;
            const preview = element('span', 'x-preview x-match');
            if (!highlight(preview, body.textContent, pattern)) continue;
            const original = summary.querySelector('.x-preview');
            if (original) original.replaceWith(preview);
            else summary.append(preview);
        }
    }

    function jsonMatches(data, term) {
        const results = element('div', 'json-tree json-results');
        const status = element('div', 'json-status');
        status.setAttribute('role', 'status');
        results.append(status);
        const pattern = literalPattern(term);
        const matches = [];

        function visit(value, path, key) {
            const nested = isContainer(value);
            const text = nested ? '' : typeof value === 'string' ? value : literal(value);
            if (pattern.test(key) || pattern.test(text)) {
                matches.push({ path, text: nested ? jsonLabel(value) : text, nested });
            }
            if (!nested) return;
            const array = Array.isArray(value);
            for (const name of Object.keys(value)) {
                const key = jsonKey(name);
                const part = array ? `[${name}]` : key === name ? '.' + name : '[' + key + ']';
                visit(value[name], path + part, array ? '' : name);
            }
        }
        visit(data, '$', '');
        const count = matches.length;
        status.textContent = count === 0 ? 'No matching keys or values' : count === 1 ? '1 match' : `${count} matches`;
        appendPage(results, count, index => {
            const { path, text, nested } = matches[index];
            const row = element('div', 'json-hit');
            const label = element('span', 'json-path');
            highlight(label, path, pattern);
            const copy = copyButton(path);
            copy.title = 'Copy JSON path';
            copy.setAttribute('aria-label', copy.title);
            const preview = element('div', nested ? 'json-meta' : 'json-preview');
            highlight(preview, text, pattern);
            row.append(label, copy, preview);
            return row;
        });
        return results;
    }

    function enhanceJson(root) {
        for (const pre of root.querySelectorAll('pre[data-json="true"]')) {
            if (pre.dataset.jsonDone || pre.closest('details:not([open])')) continue;
            pre.dataset.jsonDone = 'true';
            const raw = pre.textContent || '';
            if (raw.length > 256 * 1024) continue;
            let data;
            try {
                data = JSON.parse(raw, preserveNumber);
            } catch {
                continue;
            }
            const tree = element('div', 'json-tree');
            tree.append(jsonNode(data));
            const bar = element('div', 'json-bar');
            const search = element('input', 'json-search');
            search.type = 'search';
            search.maxLength = 256;
            search.placeholder = 'Find key or value';
            search.setAttribute('aria-label', 'Find JSON key or value');
            const modes = element('div', 'json-modes');
            modes.setAttribute('role', 'group');
            modes.setAttribute('aria-label', 'JSON view');
            const browse = element('button', '', 'Tree');
            const text = element('button', '', 'Text');
            browse.type = text.type = 'button';
            modes.append(browse, text);
            const field = element('label', 'json-find');
            field.append(search);
            bar.append(modes, field);
            const results = element('div', 'json-filter');
            pre.before(bar, tree, results);
            function showText(active) {
                browse.setAttribute('aria-pressed', String(!active));
                text.setAttribute('aria-pressed', String(active));
                pre.hidden = !active;
                field.hidden = active;
                tree.hidden = active || !!search.value;
                results.hidden = active || !search.value;
            }
            browse.onclick = () => showText(false);
            text.onclick = () => showText(true);
            search.oninput = () => {
                results.replaceChildren();
                if (search.value) results.append(jsonMatches(data, search.value));
                showText(false);
            };
            showText(false);
        }
    }

    // =========================================================================
    // On-Demand Raw Wire Body Loader (works in Workbench & /request)
    // =========================================================================
    document.addEventListener('click', async (event) => {
        const btn = event.target.closest('[data-body-url]');
        if (!btn) return;
        const container = btn.closest('.space-y-2')?.querySelector('.body-viewer');
        if (!container) return;
        const prevText = btn.textContent;
        btn.disabled = true;
        btn.textContent = 'Loading…';
        try {
            const resp = await fetch(btn.dataset.bodyUrl, { headers: { Accept: 'application/json' } });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            container.hidden = false;

            const box = document.createElement('div');
            box.className = 'code-box';
            const head = document.createElement('div');
            head.className = 'code-box-head';

            const title = document.createElement('span');
            const flags = [
                btn.dataset.bodyLabel || 'Body',
                `${data.bytes.toLocaleString()} B`,
                data.complete ? 'complete' : 'incomplete',
                data.truncated ? 'preview truncated' : null,
            ].filter(Boolean);
            title.textContent = flags.join(' · ');

            const actions = document.createElement('div');
            actions.className = 'flex items-center gap-1.5';
            actions.append(copyButton());

            if (btn.dataset.bodyDl) {
                const dl = document.createElement('a');
                dl.className = 'copy-btn';
                dl.href = btn.dataset.bodyDl;
                dl.textContent = 'Download';
                actions.append(dl);
            }

            head.append(title, actions);
            const pre = document.createElement('pre');
            if (data.kind === 'json') pre.dataset.json = 'true';
            pre.textContent = data.text;
            box.append(head, pre);
            container.replaceChildren(box);
            enhanceJson(box);
        } catch (err) {
            container.hidden = false;
            const msg = document.createElement('p');
            msg.className = 'text-xs text-failure';
            msg.textContent = `Could not load body: ${err.message}`;
            container.replaceChildren(msg);
        } finally {
            btn.disabled = false;
            btn.textContent = prevText;
        }
    });

    document.addEventListener('toggle', ({ target }) => {
        if (!target.matches('details[open]') || target.closest('.json-tree')) return;
        enhanceMarkdown(target);
        enhanceJson(target);
    }, true);
    enhanceMarkdown(document);
    enhanceJson(document);

    // =========================================================================
    // Session Workbench Controller
    // =========================================================================
    const wb = document.querySelector('.workbench');
    if (!wb) return;

    const feed = document.getElementById('feed');
    const tree = document.getElementById('tree');
    const inspect = document.getElementById('inspect');
    const exportMenu = wb.querySelector('.x-export');
    const skipLink = document.querySelector('.skip-link');
    skipLink?.setAttribute('href', '#feed');
    skipLink?.addEventListener('click', (event) => {
        event.preventDefault();
        feed.focus();
    });
    let inspectorRequest = null;
    let inspectorToken = 0;
    let inspectorOrigin = null;
    const narrow = matchMedia('(max-width: 960px)');
    const branchButton = wb.querySelector('[data-tree-toggle]');
    let modal;

    function syncWidth(wide = wb.hasAttribute('data-wide')) {
        wb.toggleAttribute('data-wide', wide);
        const button = inspect.querySelector('[data-inspect-wide]');
        button.setAttribute('aria-pressed', String(wide));
        button.title = wide ? 'Restore panel width' : 'Widen panel';
    }

    function syncPanels() {
        if (!narrow.matches) delete wb.dataset.mobilePane;
        modal = narrow.matches ? (wb.dataset.inspecting ? inspect : wb.dataset.mobilePane ? tree : null) : null;
        for (const el of [feed, tree, inspect, wb.querySelector('header'), skipLink]) {
            if (!el) continue;
            el.inert = Boolean(modal && el !== modal);
            if (el === modal) {
                el.setAttribute('role', 'dialog');
                el.setAttribute('aria-modal', 'true');
            } else if (el === tree || el === inspect) {
                el.removeAttribute('role');
                el.removeAttribute('aria-modal');
            }
        }
        branchButton?.setAttribute('aria-expanded', String(narrow.matches ? modal === tree : !wb.dataset.treeCollapsed));
        if (modal && !modal.contains(document.activeElement)) {
            const target = modal === inspect ? inspect : modal.querySelector('button');
            target?.focus({ preventScroll: true });
        }
    }
    narrow.addEventListener('change', syncPanels);

    // Restore saved pane widths & collapsed sidebar state
    const savedTreeW = localStorage.getItem('mpx-tree-w');
    if (savedTreeW) wb.style.setProperty('--tree-width', `${savedTreeW}px`);
    const savedInspectW = localStorage.getItem('mpx-inspect-w');
    if (savedInspectW) wb.style.setProperty('--inspect-width', `${savedInspectW}px`);
    if (localStorage.getItem('mpx-tree-collapsed') === 'true') {
        wb.dataset.treeCollapsed = 'true';
    }

    // Resizable pane handles
    for (const handle of wb.querySelectorAll('.wb-resizer')) {
        handle.addEventListener('pointerdown', (e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            handle.setPointerCapture(e.pointerId);
            const which = handle.dataset.resize;
            const startX = e.clientX;
            const target = which === 'tree' ? tree : inspect;
            if (!target) return;
            const startWidth = target.getBoundingClientRect().width;
            const onMove = (ev) => {
                const delta = ev.clientX - startX;
                if (which === 'inspect' && wb.hasAttribute('data-wide')) syncWidth(false);
                const next = which === 'tree'
                    ? Math.max(190, Math.min(420, startWidth + delta))
                    : Math.max(320, Math.min(window.innerWidth * 0.72, startWidth - delta));
                wb.style.setProperty(which === 'tree' ? '--tree-width' : '--inspect-width', `${Math.round(next)}px`);
            };
            const onUp = () => {
                handle.removeEventListener('pointermove', onMove);
                handle.removeEventListener('pointerup', onUp);
                handle.removeEventListener('pointercancel', onUp);
                if (which === 'inspect' && wb.hasAttribute('data-wide')) return;
                const finalWidth = Math.round(target.getBoundingClientRect().width);
                localStorage.setItem(which === 'tree' ? 'mpx-tree-w' : 'mpx-inspect-w', String(finalWidth));
            };
            handle.addEventListener('pointermove', onMove);
            handle.addEventListener('pointerup', onUp);
            handle.addEventListener('pointercancel', onUp);
        });
    }

    // Branch sidebar filter
    const treeSearch = tree?.querySelector('input[type="search"]');
    if (treeSearch) {
        const branches = [...tree.querySelectorAll('.x-branch')];
        treeSearch.addEventListener('input', () => {
            const term = treeSearch.value.trim().toLowerCase();
            for (const branch of branches) {
                branch.hidden = !`${branch.title} ${branch.textContent}`.toLowerCase().includes(term);
            }
            const status = tree.querySelector('[role="status"]');
            if (status) status.hidden = branches.some((a) => !a.hidden);
        });
    }

    function inspectorUrlWithoutSelection() {
        const url = new URL(location.href);
        for (const key of ['step', 'action', 'call', 'pane', 'raw', 'messages']) url.searchParams.delete(key);
        return url;
    }

    function closeInspector(updateHistory = true) {
        const active = document.activeElement;
        const restoreFocus = wb.dataset.inspecting && (inspect.contains(active) || active === document.body);
        inspectorToken += 1;
        inspectorRequest?.abort();
        inspectorRequest = null;
        inspect.removeAttribute('aria-busy');
        delete wb.dataset.inspecting;
        delete wb.dataset.mobilePane;
        syncPanels();
        if (updateHistory) {
            const url = inspectorUrlWithoutSelection();
            if (pageNumber() > 1 && !isFiltered()) url.searchParams.set('page', pageNumber());
            else url.searchParams.delete('page');
            history.replaceState(history.state, '', url);
        }
        updateCurrentHighlight(new URL(location.href));
        if (restoreFocus) {
            inspectorOrigin?.focus({ preventScroll: true });
            if (document.activeElement !== inspectorOrigin) filterInput.focus();
        }
    }

    // No-reload Inspector fetch + history sync
    async function loadInspector(href, pushHistory, origin) {
        const targetUrl = new URL(href, location.origin);
        if (targetUrl.pathname !== '/session') {
            location.href = href;
            return;
        }
        // Only intercept if staying in the same session, trajectory, and feed mode.
        const currentTab = wb.dataset.mode === 'calls' ? 'calls' : null;
        const nextTab = targetUrl.searchParams.get('tab');
        const nextTraj = targetUrl.searchParams.get('trajectory') || wb.dataset.trajectory;
        if (
            targetUrl.searchParams.get('id') !== wb.dataset.sessionId ||
            nextTab !== currentTab ||
            (currentTab !== 'calls' && nextTraj !== wb.dataset.trajectory)
        ) {
            location.href = href;
            return;
        }

        const requestToken = ++inspectorToken;
        inspectorRequest?.abort();
        inspectorRequest = new AbortController();
        const fragmentUrl = new URL('/session/inspect', location.origin);
        fragmentUrl.search = targetUrl.search;
        if (pushHistory && targetUrl.href !== location.href) history.pushState(history.state, '', targetUrl);
        const opening = !wb.dataset.inspecting;
        wb.dataset.inspecting = 'true';
        inspect.removeAttribute('data-failed');
        syncPanels();
        const row = updateCurrentHighlight(targetUrl);
        if (opening || origin || (row && !row.contains(inspectorOrigin))) {
            inspectorOrigin = origin || (row ? rowLink(row) : filterInput);
        }
        inspect.focus({ preventScroll: true });
        inspect.querySelector('.inspect-body').textContent = 'Loading...';
        inspect.setAttribute('aria-busy', 'true');
        try {
            const resp = await fetch(fragmentUrl.href, {
                headers: { Accept: 'text/html' },
                signal: inspectorRequest.signal,
            });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const html = await resp.text();
            if (requestToken !== inspectorToken) return;
            const doc = new DOMParser().parseFromString(html, 'text/html');
            if (!doc.querySelector('.inspect-body')) throw new Error('Invalid inspector response');
            const hadFocus = inspect.contains(document.activeElement);
            inspect.replaceChildren(...doc.body.childNodes);
            enhanceControls(inspect);
            syncWidth();
            if (hadFocus && document.activeElement !== inspect) inspect.focus({ preventScroll: true });
            enhanceMarkdown(inspect);
            enhanceJson(inspect);
            syncAdjacent();
        } catch (error) {
            if (error.name === 'AbortError' || requestToken !== inspectorToken) return;
            inspect.dataset.failed = 'true';
            const retry = document.createElement('button');
            retry.className = 'btn';
            retry.textContent = 'Retry';
            retry.onclick = () => loadInspector(targetUrl.href, false);
            inspect.querySelector('.inspect-body').replaceChildren('Could not load inspector. ', retry);
            if (inspect.contains(document.activeElement)) retry.focus();
        } finally {
            if (requestToken === inspectorToken) {
                inspectorRequest = null;
                inspect.removeAttribute('aria-busy');
            }
        }
    }

    window.addEventListener('popstate', async () => {
        const u = new URL(location.href);
        const state = filters();
        const page = restoreFilters();
        if (page !== pageNumber() || JSON.stringify(state) !== JSON.stringify(filters()) || pageRequest) {
            await applyFeedFilters(page);
            if (location.href !== u.href) return;
        }
        if (
            u.searchParams.has('step') ||
            u.searchParams.has('call') ||
            u.searchParams.has('raw') ||
            u.searchParams.has('pane')
        ) {
            loadInspector(u.href, false);
        } else {
            closeInspector(false);
        }
    });

    // Click delegation inside Workbench
    wb.addEventListener('click', (event) => {
        if (exportMenu && !exportMenu.contains(event.target)) {
            exportMenu.open = false;
        }

        if (event.target.closest('[data-inspect-close]')) {
            closeInspector();
            return;
        }
        if (event.target.closest('[data-inspect-wide]')) {
            syncWidth(!wb.hasAttribute('data-wide'));
            return;
        }
        if (event.target.closest('[data-tree-toggle]')) {
            if (narrow.matches) {
                wb.dataset.mobilePane = 'tree';
                syncPanels();
                return;
            }
            const collapsed = wb.dataset.treeCollapsed === 'true';
            if (collapsed) delete wb.dataset.treeCollapsed;
            else wb.dataset.treeCollapsed = 'true';
            localStorage.setItem('mpx-tree-collapsed', String(!collapsed));
            syncPanels();
            return;
        }
        if (event.target.closest('[data-mobile-close="tree"]')) {
            delete wb.dataset.mobilePane;
            syncPanels();
            branchButton.focus();
            return;
        }
        const link = event.target.closest('a[href][data-inspect-link="true"]');
        if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
            event.preventDefault();
            loadInspector(link.href, true, feed.contains(link) ? link : undefined);
        } else if (!event.target.closest('a,button,details,input,pre,.json-tree,.json-bar') && !window.getSelection().toString()) {
            event.target.closest('.x-step')?.querySelector('.x-select')?.click();
        }
    });

    // Only the current page has DOM nodes. The index spans all matching pages.
    const calls = wb.dataset.mode === 'calls';
    const toolbar = feed.querySelector('[data-feed-filter]');
    new ResizeObserver(() => {
        feed.style.setProperty('--toolbar-height', `${toolbar.offsetHeight}px`);
    }).observe(toolbar);
    const filterInput = toolbar.querySelector('[data-filter-text]');
    const filterToggle = toolbar.querySelector('[aria-controls="feed-filters"]');
    const filterGroup = toolbar.querySelector('#feed-filters');
    const flagCount = filterToggle.querySelector('[data-filter-count]');
    const flagButtons = [...toolbar.querySelectorAll('[data-filter-flag]')];
    const expandAllBtn = toolbar.querySelector('[data-expand-all]');
    const filterStatus = element('div', 'filter-status');
    const filterCount = element('span', 'filter-count');
    filterCount.setAttribute('role', 'status');
    const clearFilters = element('button', 'trace-link', 'Clear filters');
    clearFilters.type = 'button';
    clearFilters.onclick = resetFilters;
    filterStatus.append(filterCount, clearFilters);
    filterStatus.hidden = true;
    toolbar.append(filterStatus);
    const feedback = element('p', 'filter-empty');
    feedback.setAttribute('role', 'status');
    toolbar.after(feedback);
    const rowLink = row => row.matches('a') ? row : row.querySelector('.x-select');
    let panel = feed.querySelector('.x-window');
    let points = [];
    let positions = new Map();
    let rows = [];
    let current = -1;
    let pageRequest;
    let indexedFilters;
    let searchTimer;
    const pageSize = Number(panel.dataset.pageSize);
    const pageNumber = () => Number(panel.dataset.page);
    const pageStart = () => (pageNumber() - 1) * pageSize;

    function sessionUrl(path) {
        const url = new URL(path, location.origin);
        url.searchParams.set('id', wb.dataset.sessionId);
        url.searchParams.set('trajectory', wb.dataset.trajectory);
        if (calls) url.searchParams.set('tab', 'calls');
        return url;
    }

    function pointUrl(point, params) {
        const url = sessionUrl('/session');
        if (!calls) url.searchParams.set('step', point.index);
        if (point.call && (calls || params?.has('call'))) url.searchParams.set('call', point.call);
        for (const key of ['pane', 'raw']) {
            if (params?.has(key)) url.searchParams.set(key, params.get(key));
        }
        return url;
    }

    function syncAdjacent() {
        if (current < 0) return;
        const params = new URL(location.href).searchParams;
        for (const link of inspect.querySelectorAll('[data-offset]')) {
            const point = points[current + Number(link.dataset.offset)];
            if (point) {
                link.href = pointUrl(point, params);
                link.removeAttribute('aria-disabled');
            } else {
                link.removeAttribute('href');
                link.setAttribute('aria-disabled', 'true');
            }
        }
    }

    function updateCurrentHighlight(url, reveal = true) {
        const key = url.searchParams.get(calls ? 'call' : 'step');
        current = positions.get(key) ?? -1;
        panel.querySelector('[aria-current]')?.removeAttribute('aria-current');
        const row = rows[current - pageStart()];
        if (row) {
            row.setAttribute('aria-current', 'location');
            if (reveal) row.scrollIntoView({ block: 'nearest' });
        } else if (reveal && current >= 0) {
            applyFeedFilters(Math.floor(current / pageSize) + 1);
        } else if (reveal && key && isFiltered()) {
            resetFilters();
        }
        if (reveal && current >= 0) chart.select(current);
        return row;
    }

    function filters() {
        return {
            search: filterInput.value.trim(),
            flags: flagButtons.filter(b => b.getAttribute('aria-pressed') === 'true').map(b => b.dataset.filterFlag),
        };
    }

    function isFiltered(state = filters()) {
        return !!(state.search || state.flags.length);
    }

    function showFilters(open) {
        filterGroup.hidden = !open;
        filterToggle.setAttribute('aria-expanded', String(open));
    }
    filterToggle.onclick = () => showFilters(filterGroup.hidden);

    function restoreFilters() {
        const params = new URLSearchParams(location.search);
        const state = history.state ?? {
            search: params.get('search'),
            flags: params.get('flags')?.split(','),
        };
        filterInput.value = state.search || '';
        for (const btn of flagButtons) {
            btn.setAttribute('aria-pressed', String(!!state.flags?.includes(btn.dataset.filterFlag)));
        }
        showFilters(!!state.flags?.length);
        return state.page || pageNumber();
    }

    function resetFilters() {
        filterInput.value = '';
        for (const button of flagButtons) button.setAttribute('aria-pressed', 'false');
        applyFeedFilters();
        filterInput.focus();
    }

    function renderPage(next, state, initial = false) {
        const index = next.querySelector('template[data-points]');
        if (index) {
            points = JSON.parse(index.content.textContent);
            index.remove();
            indexedFilters = JSON.stringify(state);
            positions = new Map();
            points.forEach((p, i) => positions.set(calls ? p.call : String(p.index), i));
        }
        if (next !== panel) {
            panel.replaceWith(next);
            panel = next;
            enhanceMarkdown(panel);
            enhanceJson(panel);
        }
        rows = [...panel.querySelectorAll('.x-list > :is(.x-step, .x-call)')];
        if (calls) waterfall(rows);
        else if (state.search) previewMatches(panel, state.search);
        const url = new URL(location.href);
        // A direct call link may have been resolved to a step by the server.
        if (!calls && !url.searchParams.has('step') && url.searchParams.has('call')) {
            const selected = panel.querySelector('[aria-current]');
            if (selected) {
                url.searchParams.set('step', selected.dataset.index);
                url.searchParams.set('trajectory', wb.dataset.trajectory);
                history.replaceState(history.state, '', url);
            }
        }
        const row = updateCurrentHighlight(url, false);
        if (!initial && url.searchParams.has(calls ? 'call' : 'step') && current < 0) closeInspector();
        if (row && !inspectorOrigin?.isConnected) inspectorOrigin = rowLink(row);
        syncAdjacent();
        syncExpansion();
        if (index) chart.refresh();
        else chart.select(current < 0 ? pageStart() : current, current < 0);
        filterStatus.hidden = !isFiltered(state);
        flagCount.textContent = state.flags.length || '';
        filterCount.textContent = points.length === 1 ? '1 match' : `${points.length.toLocaleString()} matches`;
        feedback.hidden = true;
        if (!points.length && isFiltered(state)) {
            feedback.textContent = calls ? 'No matching calls.' : 'No matching steps.';
            feedback.hidden = false;
        }
        const page = pageNumber();
        // Keep typed searches local to this history entry. A shared link to
        // a step can locate its page even outside the current search.
        const address = new URL(location.href);
        for (const key of ['page', 'revision', 'search', 'flags']) address.searchParams.delete(key);
        if (page > 1 && !isFiltered(state) && current < 0) address.searchParams.set('page', page);
        history.replaceState({ ...state, page }, '', address);
        if (row) row.scrollIntoView({ block: 'nearest' });
        else if (!initial) feed.scrollTop = 0;
    }

    async function applyFeedFilters(page) {
        clearTimeout(searchTimer);
        pageRequest?.abort();
        const request = new AbortController();
        pageRequest = request;
        const state = filters();
        const url = sessionUrl('/session/feed');
        if (indexedFilters === JSON.stringify(state)) url.searchParams.set('revision', panel.dataset.revision);
        if (state.search) url.searchParams.set('search', state.search);
        if (state.flags.length) url.searchParams.set('flags', state.flags.join(','));
        if (page) url.searchParams.set('page', page);
        else {
            const key = calls ? 'call' : 'step';
            const value = new URL(location.href).searchParams.get(key);
            if (value) url.searchParams.set(key, value);
        }
        panel.setAttribute('aria-busy', 'true');
        try {
            const response = await fetch(url, { signal: request.signal });
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const html = await response.text();
            if (request.signal.aborted) return;
            const doc = new DOMParser().parseFromString(html, 'text/html');
            const next = doc.querySelector('.x-window');
            if (!next) throw new Error('Invalid feed response');
            renderPage(next, state);
        } catch (error) {
            if (request.signal.aborted) return;
            const retry = element('button', 'trace-link', 'Retry');
            retry.onclick = () => applyFeedFilters(page);
            feedback.replaceChildren('Could not load this page. ', retry);
            feedback.hidden = false;
            feedback.scrollIntoView({ block: 'nearest' });
        } finally {
            if (pageRequest === request) {
                pageRequest = null;
                panel.removeAttribute('aria-busy');
            }
        }
    }

    function goToPage(page) {
        if (page === pageNumber()) return;
        const url = sessionUrl('/session');
        if (page > 1 && !isFiltered()) url.searchParams.set('page', page);
        history.pushState({ ...filters(), page }, '', url);
        closeInspector(false);
        applyFeedFilters(page);
        feed.focus({ preventScroll: true });
    }

    feed.addEventListener('click', event => {
        const link = event.target.closest('a[data-page]');
        if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        goToPage(Number(link.dataset.page));
    });
    feed.addEventListener('focusin', event => {
        if (event.target.matches('.x-pages input')) event.target.select();
    });
    feed.addEventListener('keydown', event => {
        const input = event.target;
        if (event.key === 'Enter' && input.matches('.x-pages input') && input.value && input.reportValidity()) {
            goToPage(input.valueAsNumber);
        }
    });
    filterInput.addEventListener('input', () => {
        pageRequest?.abort();
        clearTimeout(searchTimer);
        searchTimer = setTimeout(applyFeedFilters, 150);
    });
    for (const btn of flagButtons) {
        btn.addEventListener('click', () => {
            const pressed = btn.getAttribute('aria-pressed') === 'true';
            btn.setAttribute('aria-pressed', String(!pressed));
            applyFeedFilters();
        });
    }
    const disclosures = '.x-step details:not(.json-tree details)';
    function syncExpansion() {
        if (!expandAllBtn) return;
        expandAllBtn.disabled = !panel.querySelector(disclosures);
        const action = panel.querySelector(`${disclosures}[open]`) ? 'Collapse' : 'Expand';
        expandAllBtn.textContent = action;
        expandAllBtn.title = action + (points.length > pageSize ? ' page' : ' all');
        expandAllBtn.setAttribute('aria-label', expandAllBtn.title);
    }
    if (expandAllBtn) {
        let frame;
        feed.addEventListener('toggle', event => {
            if (!event.target.matches(disclosures) || frame) return;
            frame = requestAnimationFrame(() => {
                frame = null;
                syncExpansion();
            });
        }, true);
        expandAllBtn.addEventListener('click', () => {
            const expand = !panel.querySelector(`${disclosures}[open]`);
            for (const d of panel.querySelectorAll(disclosures)) d.open = expand;
        });
    }

    // Keyboard shortcuts
    document.addEventListener('keydown', (event) => {
        const inInput = event.target.matches('input, textarea, select');
        if (modal && event.key === 'Tab') {
            const controls = [...modal.querySelectorAll('a[href],button:enabled,input,summary,[tabindex="0"]')]
                .filter(el => el.getClientRects().length);
            const index = controls.indexOf(document.activeElement);
            if (index < 0 || (event.shiftKey ? index === 0 : index === controls.length - 1)) {
                event.preventDefault();
                controls.at(event.shiftKey ? -1 : 0)?.focus();
            }
            return;
        }
        if (event.key === 'Escape') {
            if (exportMenu?.open) {
                exportMenu.open = false;
                exportMenu.querySelector('summary').focus();
                return;
            }
            if (!filterGroup.hidden && (filterToggle === event.target || filterGroup.contains(event.target))) {
                showFilters(false);
                filterToggle.focus();
                return;
            }
            if (event.target.matches('.x-pages input')) {
                event.target.value = pageNumber();
                feed.focus({ preventScroll: true });
                return;
            }
            if (inInput && event.target.value) {
                event.target.value = '';
                event.target.dispatchEvent(new Event('input'));
                return;
            }
            if (wb.dataset.mobilePane) {
                tree.querySelector('[data-mobile-close]').click();
                return;
            }
            if (wb.dataset.inspecting === 'true') {
                closeInspector();
            }
            return;
        }
        if (inInput || event.ctrlKey || event.metaKey || event.altKey) return;

        if (event.key === '/') {
            if (filterInput) {
                event.preventDefault();
                (modal ? treeSearch : filterInput)?.focus();
            }
        } else if (event.key === '[') {
            if (modal === tree) tree?.querySelector('[data-mobile-close]').click();
            else if (!modal) branchButton?.click();
        } else if (event.key === 'i') {
            if (wb.dataset.inspecting === 'true') closeInspector();
            else if (!modal && rows.length) {
                const row = rows.find(item => item.contains(inspectorOrigin)) || rows[0];
                loadInspector(rowLink(row).href, true);
            }
        } else if (event.key === 'j' || event.key === 'k') {
            if (modal && modal === tree) return;
            const offset = event.key === 'j' ? 1 : -1;
            const next = points[current < 0 ? pageStart() : current + offset];
            if (!next) return;
            event.preventDefault();
            loadInspector(pointUrl(next, new URL(location.href).searchParams).href, true);
        }
    });

    // =========================================================================
    // Waterfall and telemetry chart
    // =========================================================================
    function elapsed(ms) {
        if (ms === 0) return '0 ms';
        if (ms >= 60000) return `${Math.floor(ms / 60000)}m ${Math.floor(ms / 1000) % 60}s`;
        const [scale, unit] = ms >= 1000 ? [0.001, 's'] : ms >= 1 ? [1, 'ms'] : ms >= 0.001 ? [1000, 'µs'] : [1e6, 'ns'];
        return `${Number((ms * scale).toPrecision(3))} ${unit}`;
    }

    function waterfall(rows) {
        const spans = rows
            .filter((r) => r.dataset.startNs && r.dataset.durationNs)
            .map((row) => {
                const start = BigInt(row.dataset.startNs);
                const duration = BigInt(row.dataset.durationNs);
                const first = row.dataset.firstNs ? BigInt(row.dataset.firstNs) : null;
                return { row, start, end: start + duration, first };
            });
        if (!spans.length) return;
        const origin = spans.reduce((min, s) => (s.start < min ? s.start : min), spans[0].start);
        const limit = spans.reduce((max, s) => (s.end > max ? s.end : max), origin);
        const range = Number(limit - origin);
        if (!range) return;

        const axis = document.createElement('div');
        axis.className = 'x-time-axis';
        const label = document.createElement('span');
        label.textContent = 'Page timing · Orange shows time to first token';
        const ticks = document.createElement('span');
        for (const fraction of [0, 0.5, 1]) {
            const tick = document.createElement('span');
            tick.textContent = elapsed((range * fraction) / 1e6);
            ticks.append(tick);
        }
        axis.append(label, ticks);
        rows[0].before(axis);

        for (const { row, start, end, first } of spans) {
            const offset = Number(start - origin);
            const duration = Number(end - start);
            const bar = document.createElement('span');
            bar.className = 'x-span';
            const mark = document.createElement('i');
            mark.className = 'x-span-bar';
            mark.style.left = `min(${(offset / range) * 100}%, 100% - 2px)`;
            mark.style.width = `${(duration / range) * 100}%`;
            bar.append(mark);

            if (first !== null && first > 0n && Number(first) <= duration) {
                const ttft = document.createElement('i');
                ttft.className = 'x-span-ttft';
                ttft.style.left = `min(${(offset / range) * 100}%, 100% - 2px)`;
                ttft.style.width = `${(Number(first) / range) * 100}%`;
                bar.append(ttft);
            }

            const durText = elapsed(duration / 1e6);
            const ttftText = first !== null ? ` · TTFT ${elapsed(Number(first) / 1e6)}` : '';
            bar.title = `Start +${elapsed(offset / 1e6)} · Duration ${durText}${ttftText}`;
            bar.setAttribute('aria-label', bar.title);
            bar.setAttribute('role', 'img');
            row.append(bar);

            const value = document.createElement('small');
            value.textContent = durText;
            row.querySelector('.x-outcome')?.append(value);
        }
    }

    function cssVar(name, fallback) {
        return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
    }

    function readColors() {
        return {
            'Other input': cssVar('--color-metric-in', '#818cf8'),
            'Cache read': cssVar('--color-metric-cache', '#5cc8f5'),
            Output: cssVar('--color-metric-out', '#34d399'),
            'First token': cssVar('--color-accent', '#ff8a4c'),
            Remaining: cssVar('--color-success', '#34d399'),
            Duration: cssVar('--color-role-tool', '#38bdf8'),
            USD: cssVar('--color-metric-cost', '#ff8a4c'),
            grid: cssVar('--color-edge', '#262b36'),
            muted: cssVar('--color-muted', '#8b93a6'),
        };
    }

    function traceChart() {
        const valid = n => Number.isFinite(n) && n >= 0;
        const money = n => `$${Number(n.toPrecision(4))}`;
        const label = p => `${calls ? 'Call' : 'Step'} ${p.index}`;
        const modes = {
            Tokens: {
                has: p => valid(p.input) || valid(p.cacheRead) || valid(p.output),
                parts(p) {
                    const read = valid(p.input) ? Math.min(p.cacheRead, p.input) : p.cacheRead;
                    return [['Other input', valid(read) ? p.input - read : p.input], ['Cache read', read], ['Output', p.output]];
                },
            },
            Latency: {
                has: p => valid(p.duration),
                parts: p => valid(p.first) && p.first <= p.duration
                    ? [['First token', p.first], ['Remaining', p.duration - p.first]]
                    : [['Duration', p.duration]],
            },
            Cost: { has: p => valid(p.cost), parts: p => [['USD', p.cost]] },
        };
        const colors = readColors();
        const toggle = element('button', 'btn btn-sm', 'Chart');
        toggle.title = 'View chart';
        const box = element('section', 'trace-chart');
        box.id = 'trace-chart';
        toggle.setAttribute('aria-controls', box.id);
        toolbar.insertBefore(toggle, filterGroup);
        toolbar.after(box);
        box.setAttribute('aria-label', calls ? 'Call overview' : 'Trajectory overview');
        const tabs = element('div', 'trace-modes');
        const summary = element('div', 'trace-summary');
        const legend = element('div', 'trace-legend');
        const readout = element('a', '');
        readout.dataset.inspectLink = 'true';
        const plot = element('div', 'trace-plot');
        const canvas = document.createElement('canvas');
        const cursor = element('span', 'trace-cursor');
        const axis = element('div', 'trace-axis');
        const density = element('span', '');
        canvas.tabIndex = 0;
        canvas.setAttribute('role', 'slider');
        canvas.setAttribute('aria-label', calls ? 'Select call' : 'Select step');
        canvas.setAttribute('aria-valuemin', '1');
        canvas.title = 'Click to inspect · Arrow keys to select · Enter to inspect';
        plot.append(canvas, cursor, axis);
        box.append(tabs, summary, plot, legend, readout);
        const ctx = canvas.getContext('2d');
        let expanded = localStorage.getItem('mpx-chart') === 'true';
        let metric = calls ? 'Latency' : 'Tokens';
        let index = 0;
        let series;
        let peak;
        let gutter = 0;
        let slot = 0;
        let columns = [];
        const start = col => Math.floor(col * points.length / columns.length);
        const column = i => Math.ceil((i + 1) * columns.length / points.length) - 1;
        const format = n => metric === 'Latency' ? elapsed(n) : metric === 'Cost' ? money(n) : n.toLocaleString();

        // Pointer motion only moves the cursor over the existing bars.
        function moveCursor() {
            if (columns.length) cursor.style.left = `${gutter + (column(index) + 0.5) * slot}px`;
        }

        function draw() {
            if (box.hidden || !series) return;
            const w = canvas.clientWidth;
            const h = canvas.clientHeight;
            if (!w || !h) return;
            const scale = window.devicePixelRatio || 1;
            canvas.width = Math.round(w * scale);
            canvas.height = Math.round(h * scale);
            ctx.setTransform(scale, 0, 0, scale, 0, 0);
            const fmt = n => metric === 'Latency' ? elapsed(n) :
                (metric === 'Cost' ? '$' : '') + n.toLocaleString(undefined, { notation: 'compact', maximumSignificantDigits: 3 });
            const labels = [fmt(peak), fmt(peak / 2), '0'];
            ctx.font = '11px ui-monospace, monospace';
            ctx.textBaseline = 'middle';
            gutter = Math.min(w * 0.32, Math.ceil(Math.max(...labels.map(k => ctx.measureText(k).width))) + 14);
            axis.style.marginLeft = `${gutter}px`;
            labels.forEach((text, i) => {
                const y = 8 + (i * (h - 16)) / 2;
                ctx.fillStyle = colors.grid;
                ctx.fillRect(gutter, y, w - gutter, 1);
                ctx.fillStyle = colors.muted;
                ctx.fillText(text, 0, y, gutter - 6);
            });

            // Pick one real, highest-total sample per column. Summing or averaging
            // would distort spikes and mixing segments could invent a larger peak.
            const count = Math.max(1, Math.min(points.length, Math.floor((w - gutter) / 2)));
            columns = new Array(count);
            slot = (w - gutter) / count;
            const width = Math.min(28, slot < 4 ? slot : slot * 0.75);
            density.textContent = count === points.length ? '' : 'Peak per group';
            for (let col = 0; col < count; col++) {
                const end = start(col + 1);
                let best = start(col);
                for (let i = best + 1; i < end; i++) {
                    if (series[i].total > series[best].total) best = i;
                }
                columns[col] = best;
                const x = gutter + (col + 0.5) * slot - width / 2;
                let bottom = h - 8;
                for (const [name, n] of series[best].parts) {
                    const height = peak ? (n / peak) * (h - 16) : 0;
                    bottom -= height;
                    ctx.fillStyle = colors[name];
                    ctx.fillRect(x, bottom, width, height);
                }
                if (bottom === h - 8) {
                    ctx.fillStyle = colors.grid;
                    ctx.fillRect(x, bottom, width, 2);
                }
            }
            moveCursor();
        }

        function select(i, preferRecorded = false) {
            if (box.hidden || !series) return;
            index = Math.max(0, Math.min(points.length - 1, i));
            if (preferRecorded && series[index].total < 0) {
                const end = Math.min(index + pageSize, points.length);
                for (let next = index + 1; next < end; next++) {
                    if (series[next].total >= 0) { index = next; break; }
                }
            }
            const p = points[index];
            const { parts, total } = series[index];
            let value = 'Not recorded';
            if (parts.length) {
                if (metric === 'Tokens') {
                    value = parts.map(([k, n]) => `${n.toLocaleString()} ${k.toLowerCase()}`).join(' / ');
                } else {
                    value = format(total) + (parts.length === 2 ? ` · ${elapsed(p.first)} TTFT` : '');
                }
            }
            const kind = p.kind[0].toUpperCase() + p.kind.slice(1);
            readout.replaceChildren(element('strong', '', label(p)), ` · ${kind} · ${value}`);
            readout.title = `Inspect ${label(p).toLowerCase()}`;
            readout.href = pointUrl(p);
            canvas.setAttribute('aria-valuenow', String(index + 1));
            canvas.setAttribute('aria-valuetext', readout.textContent);
            moveCursor();
        }

        function switchTo(name) {
            metric = name;
            box.dataset.metric = metric;
            for (const button of tabs.children) {
                button.setAttribute('aria-pressed', String(button.textContent === metric));
            }
            const keys = new Set();
            let peakIndex = 0;
            let errors = 0;
            let firstError;
            peak = -1;
            series = points.map((p, i) => {
                if (p.kind === 'Error') {
                    firstError ??= i;
                    errors++;
                }
                const parts = modes[metric].parts(p).filter(([, n]) => valid(n));
                let total = parts.length ? 0 : -1;
                for (const [key, n] of parts) {
                    keys.add(key);
                    total += n;
                }
                if (total > peak) {
                    peak = total;
                    peakIndex = i;
                }
                return { parts, total };
            });
            canvas.setAttribute('aria-valuemax', String(points.length));
            summary.replaceChildren();
            function jump(text, i, cls) {
                const a = element('a', cls, text);
                a.href = pointUrl(points[i]);
                a.dataset.inspectLink = 'true';
                a.title = label(points[i]);
                a.onmouseenter = a.onfocus = () => select(i);
                summary.append(a);
            }
            if (errors) jump(`${errors} error${errors === 1 ? '' : 's'}`, firstError, 'text-failure');
            jump(`Peak ${format(peak)}`, peakIndex, 'text-ink');
            legend.replaceChildren();
            for (const key of keys) {
                const item = element('span', '');
                const mark = element('i', '');
                mark.style.backgroundColor = colors[key];
                item.append(mark, key);
                legend.append(item);
            }
            axis.replaceChildren(label(points[0]), density, points.length > 1 ? label(points.at(-1)) : '');
            draw();
            select(index, current < 0);
        }

        function refresh() {
            series = null;
            columns = [];
            const available = Object.keys(modes).filter(name => points.some(modes[name].has));
            toggle.hidden = !available.length;
            box.hidden = !expanded || toggle.hidden;
            toggle.setAttribute('aria-expanded', String(!box.hidden));
            if (box.hidden) return;
            tabs.replaceChildren();
            for (const name of available) {
                const button = element('button', '', name);
                button.type = 'button';
                button.onclick = () => switchTo(name);
                tabs.append(button);
            }
            index = current >= 0 ? current : pageStart();
            switchTo(available.includes(metric) ? metric : available[0]);
        }
        toggle.onclick = () => {
            if (!box.hidden && box.getBoundingClientRect().top < toolbar.getBoundingClientRect().bottom - 1) {
                feed.scrollTop = 0;
                return;
            }
            expanded = !expanded;
            localStorage.setItem('mpx-chart', String(expanded));
            refresh();
            if (expanded) feed.scrollTop = 0;
        };

        function pointAt(e) {
            if (e.offsetX < gutter || !columns.length) return undefined;
            return columns[Math.min(columns.length - 1, Math.floor((e.offsetX - gutter) / slot))];
        }
        canvas.addEventListener('pointermove', e => {
            const i = pointAt(e);
            if (e.isPrimary && i !== undefined && i !== index) select(i);
        });
        canvas.addEventListener('click', e => {
            const i = pointAt(e);
            if (i === undefined) return;
            select(i);
            loadInspector(readout.href, true, canvas);
        });
        canvas.addEventListener('keydown', e => {
            const moves = {
                ArrowLeft: index - 1, ArrowDown: index - 1,
                ArrowRight: index + 1, ArrowUp: index + 1,
                PageDown: index + pageSize, PageUp: index - pageSize,
                Home: 0, End: points.length - 1,
            };
            if (e.key === 'Enter') loadInspector(readout.href, true, canvas);
            if (Object.hasOwn(moves, e.key)) {
                e.preventDefault();
                select(moves[e.key]);
            }
        });
        new ResizeObserver(draw).observe(canvas);
        return { refresh, select };
    }

    const chart = traceChart();
    const savedPage = restoreFilters();
    if ((history.state && isFiltered()) || savedPage !== pageNumber() || !panel.querySelector('template[data-points]')) {
        applyFeedFilters(savedPage);
    } else {
        renderPage(panel, filters(), true);
    }
    syncPanels();
    syncWidth();
    if (wb.dataset.inspecting) inspect.focus({ preventScroll: true });
})();
