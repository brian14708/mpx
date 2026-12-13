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

    function jsonMatches(data, term) {
        const results = element('div', 'json-tree json-results');
        const status = element('div', 'json-status');
        status.setAttribute('role', 'status');
        results.append(status);
        const query = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const pattern = new RegExp(query, 'iu');
        const matches = [];

        function highlight(parent, text) {
            const hit = pattern.exec(text);
            if (!hit) {
                parent.textContent = text.slice(0, 160) + (text.length > 160 ? '…' : '');
                return;
            }
            const start = Math.max(0, hit.index - 48);
            const end = hit.index + hit[0].length;
            parent.append((start ? '…' : '') + text.slice(start, hit.index),
                element('mark', '', hit[0]), text.slice(end, end + 100) + (end + 100 < text.length ? '…' : ''));
        }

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
            highlight(label, path);
            const copy = copyButton(path);
            copy.title = 'Copy JSON path';
            copy.setAttribute('aria-label', copy.title);
            const preview = element('div', nested ? 'json-meta' : 'json-preview');
            highlight(preview, text);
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
        if (modal && !modal.contains(document.activeElement)) modal.querySelector('button, h2')?.focus();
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
                const next = which === 'tree'
                    ? Math.max(190, Math.min(420, startWidth + delta))
                    : Math.max(320, Math.min(window.innerWidth * 0.72, startWidth - delta));
                wb.style.setProperty(which === 'tree' ? '--tree-width' : '--inspect-width', `${Math.round(next)}px`);
            };
            const onUp = () => {
                handle.removeEventListener('pointermove', onMove);
                handle.removeEventListener('pointerup', onUp);
                handle.removeEventListener('pointercancel', onUp);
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
        for (const key of ['step', 'action', 'call', 'pane', 'raw']) url.searchParams.delete(key);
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
        if (updateHistory) history.replaceState(history.state, '', inspectorUrlWithoutSelection());
        updateCurrentHighlight(new URL(location.href));
        if (restoreFocus) {
            inspectorOrigin?.focus();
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
        if (opening || origin) inspectorOrigin = origin || (row ? rowLink(row) : filterInput);
        inspect.querySelector('h2').focus({ preventScroll: true });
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
            if (hadFocus) inspect.querySelector('h2').focus({ preventScroll: true });
            enhanceControls(inspect);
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

    function updateCurrentHighlight(targetUrl) {
        const params = targetUrl.searchParams;
        const row = feedItems.find(item => item.dataset.callId
            ? item.dataset.callId === params.get('call') : item.dataset.index === params.get('step'));
        for (const item of feedItems) item.removeAttribute('aria-current');
        if (row) {
            row.setAttribute('aria-current', 'location');
            if (row.hidden) resetFilters();
            row.scrollIntoView({block:'nearest'});
            chart?.selectRow(row);
        }
        return row;
    }

    window.addEventListener('popstate', () => {
        const u = new URL(location.href);
        for (const item of feedItems) item.removeAttribute('aria-current');
        restoreFilters();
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
            if (wb.dataset.inspectWide === 'true') delete wb.dataset.inspectWide;
            else wb.dataset.inspectWide = 'true';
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
        const quickFilter = event.target.closest('[data-quick-filter]');
        if (quickFilter) {
            const flag = quickFilter.dataset.quickFilter;
            const targetBtn = feed.querySelector(`[data-filter-flag="${flag}"]`);
            if (targetBtn) {
                targetBtn.setAttribute('aria-pressed', 'true');
                applyFeedFilters();
                targetBtn.scrollIntoView({ block: 'nearest' });
            }
            return;
        }

        const link = event.target.closest('a[data-inspect-link="true"]');
        if (link && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
            event.preventDefault();
            loadInspector(link.href, true, feed.contains(link) ? link : undefined);
        } else if (!event.target.closest('a,button,details,input,pre,.json-tree,.json-bar') && !window.getSelection().toString()) {
            event.target.closest('.x-step')?.querySelector('.x-select')?.click();
        }
    });

    // In-Session Search, Flag Filters & Chart Zoom Sync
    const toolbar = feed.querySelector('[data-feed-filter]');
    const filterInput = toolbar?.querySelector('[data-filter-text]');
    const flagButtons = toolbar ? [...toolbar.querySelectorAll('[data-filter-flag]')] : [];
    const expandAllBtn = toolbar?.querySelector('[data-expand-all]');
    const feedItems = [...feed.querySelectorAll('.x-list > :is(.x-step, .x-call)')];
    let zoomRange = null; // [startIdx, endIdx) or null
    const filterCount = document.createElement('span');
    filterCount.className = 'filter-count';
    filterCount.dataset.filterCount = 'true';
    filterCount.setAttribute('role', 'status');
    toolbar?.append(filterCount);
    const searchText = feedItems.map(item => [item.textContent, item.dataset.callId,
        ...Array.from(item.querySelectorAll('[title]'), el => el.title)].join(' ').toLowerCase());
    const rowLink = row => row.matches('a') ? row : row.querySelector('.x-select');
    let visibleRows = feedItems;
    function syncAdjacent() {
        const index = visibleRows.findIndex(row => row.hasAttribute('aria-current'));
        if (index < 0) return;
        const params = new URL(location.href).searchParams;
        for (const link of inspect.querySelectorAll('[data-offset]')) {
            const row = visibleRows[index + Number(link.dataset.offset)];
            link.hidden = !row;
            if (!row) continue;
            const url = new URL(rowLink(row).href);
            const source = row.querySelector('.x-source')?.title;
            if (source && params.has('call')) url.searchParams.set('call', source);
            for (const key of ['pane','raw']) {
                if (params.has(key)) url.searchParams.set(key, params.get(key));
            }
            link.href = url.href;
        }
    }

    function resetFilters() {
        filterInput.value = '';
        for (const button of flagButtons) button.setAttribute('aria-pressed', 'false');
        zoomRange = null;
        applyFeedFilters();
        filterInput.focus();
    }

    function applyFeedFilters() {
        const term = (filterInput?.value || '').trim().toLowerCase();
        const activeFlags = new Set(
            flagButtons.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.filterFlag),
        );
        feedItems.forEach((item, idx) => {
            let visible = true;
            if (zoomRange && (idx < zoomRange[0] || idx >= zoomRange[1])) {
                visible = false;
            }
            if (visible && activeFlags.has('error') && !item.dataset.error && !item.querySelector('.x-action[data-error="true"]')) {
                visible = false;
            }
            if (visible && activeFlags.has('warning') && !item.dataset.warning) {
                visible = false;
            }
            if (visible && activeFlags.has('tools') && !(Number(item.dataset.actions) > 0)) {
                visible = false;
            }
            if (visible && activeFlags.has('compaction') && !item.dataset.compaction) {
                visible = false;
            }
            if (visible && term && !searchText[idx].includes(term)) {
                visible = false;
            }
            item.hidden = !visible;
        });
        visibleRows = feedItems.filter(item => !item.hidden);
        syncExpansion();
        const shown = visibleRows.length;
        if (feed.querySelector('.x-list > [aria-current][hidden]')) closeInspector();
        chart?.refresh();
        syncAdjacent();
        history.replaceState({search:filterInput.value, flags:[...activeFlags], zoomRange}, '');
        filterCount.textContent = `${shown} shown`;
        filterCount.hidden = shown === feedItems.length && !term && activeFlags.size === 0 && !zoomRange;
        let empty = feed.querySelector('[data-filter-empty]');
        if (!shown && feedItems.length) {
            if (!empty) {
                empty = document.createElement('p');
                empty.dataset.filterEmpty = 'true';
                empty.className = 'filter-empty';
                const clear = document.createElement('button');
                clear.className = 'trace-link';
                clear.textContent = 'Clear filters';
                clear.onclick = resetFilters;
                empty.append('No matching items. ', clear);
                toolbar?.after(empty);
            }
            empty.hidden = false;
        } else if (empty) {
            empty.hidden = true;
        }
    }

    if (filterInput) {
        filterInput.addEventListener('input', applyFeedFilters);
    }
    for (const btn of flagButtons) {
        btn.addEventListener('click', () => {
            const pressed = btn.getAttribute('aria-pressed') === 'true';
            btn.setAttribute('aria-pressed', String(!pressed));
            applyFeedFilters();
        });
    }
    const disclosures = '.x-list > .x-step:not([hidden]) details:not(.json-tree details)';
    function syncExpansion() {
        if (!expandAllBtn) return;
        expandAllBtn.disabled = !feed.querySelector(disclosures);
        expandAllBtn.textContent = feed.querySelector(`${disclosures}[open]`) ? 'Collapse all' : 'Expand all';
    }
    if (expandAllBtn) {
        feed.addEventListener('toggle', event => {
            if (event.target.matches(disclosures)) syncExpansion();
        }, true);
        expandAllBtn.addEventListener('click', () => {
            const expand = !feed.querySelector(`${disclosures}[open]`);
            for (const d of feed.querySelectorAll(disclosures)) d.open = expand;
            syncExpansion();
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
            else if (!modal && visibleRows.length) {
                const row = visibleRows.find(item => item.contains(inspectorOrigin)) || visibleRows[0];
                loadInspector(rowLink(row).href, true);
            }
        } else if (event.key === 'j' || event.key === 'k') {
            if (modal && modal === tree) return;
            const visible = visibleRows;
            if (!visible.length) return;
            const cur = visible.findIndex((el) => el.getAttribute('aria-current') === 'location');
            const nextIdx = cur < 0
                ? 0
                : Math.max(0, Math.min(visible.length - 1, cur + (event.key === 'j' ? 1 : -1)));
            if (cur === nextIdx) return;
            const adjacent = inspect.querySelector(`[data-offset="${event.key === 'j' ? 1 : -1}"]`);
            if (cur >= 0 && !inspectorRequest && !inspect.dataset.failed && adjacent && !adjacent.hidden) return adjacent.click();
            event.preventDefault();
            loadInspector(rowLink(visible[nextIdx]).href, true);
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
        label.textContent = 'Boundary waterfall (orange = TTFT)';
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
            User: cssVar('--color-role-user', '#818cf8'),
            System: cssVar('--color-role-system', '#94a3b8'),
            Agent: cssVar('--color-success', '#34d399'),
            Assistant: cssVar('--color-success', '#34d399'),
            Tool: cssVar('--color-role-tool', '#38bdf8'),
            Summary: cssVar('--color-role-compaction', '#c084fc'),
            Error: cssVar('--color-failure', '#fb7185'),
            Complete: cssVar('--color-success', '#34d399'),
            Interrupted: cssVar('--color-warning', '#fbbf24'),
            'Other input': cssVar('--color-metric-in', '#818cf8'),
            'Cache read': cssVar('--color-metric-cache', '#5cc8f5'),
            Output: cssVar('--color-metric-out', '#34d399'),
            'First token': cssVar('--color-accent', '#ff8a4c'),
            Remaining: cssVar('--color-success', '#34d399'),
            Duration: cssVar('--color-role-tool', '#38bdf8'),
            USD: cssVar('--color-metric-cost', '#ff8a4c'),
            grid: cssVar('--color-edge', '#262b36'),
            muted: cssVar('--color-muted', '#8b93a6'),
            accent: cssVar('--color-accent', '#ff8a4c'),
        };
    }

    function traceChart(rows, calls) {
        if (!rows.length) return;
        if (calls) waterfall(rows);

        const allPoints = rows.map((row, ordinal) => {
            const d = row.dataset;
            const role = d.role || 'Step';
            const kind = d.error
                ? 'Error'
                : d.compaction
                    ? 'Summary'
                    : Number(d.actions)
                        ? 'Tool'
                        : role[0].toUpperCase() + role.slice(1);
            const duration = calls ? Number(d.durationNs) / 1e6 : Number(d.duration);
            const first = calls ? Number(d.firstNs) / 1e6 : Number(d.first);
            return {
                row, ordinal,
                kind,
                duration,
                first,
                input: Number(d.input),
                cacheRead: Number(d.cacheRead),
                output: Number(d.output),
                cost: Number(d.cost),
                label: `${calls ? 'Call' : 'Step'} ${d.index}`,
                link: calls ? row : row.querySelector('.x-select'),
                actions: Number(d.actions),
            };
        });

        let points = allPoints;
        const valid = (n) => Number.isFinite(n) && n >= 0;
        const money = (n) => `$${Number(n.toPrecision(4))}`;
        const modes = {
            Activity: (p) => [[p.kind, 1]],
            Tokens: (p) => {
                const cacheRead = valid(p.input) ? Math.min(p.cacheRead, p.input) : p.cacheRead;
                const otherInput = valid(cacheRead) ? p.input - cacheRead : p.input;
                return [['Other input', otherInput], ['Cache read', cacheRead], ['Output', p.output]];
            },
            Latency: (p) =>
                valid(p.first) && p.first <= p.duration
                    ? [['First token', p.first], ['Remaining', p.duration - p.first]]
                    : [['Duration', p.duration]],
            Cost: (p) => [['USD', p.cost]],
        };

        const box = document.createElement('section');
        box.className = 'trace-chart';
        box.id = 'trace-chart';
        const toggle = document.createElement('button');
        toggle.className = 'btn btn-sm';
        toggle.textContent = 'Chart';
        toggle.setAttribute('aria-controls', box.id);
        function setExpanded(open) {
            toggle.setAttribute('aria-expanded', String(open));
            box.hidden = !open || !points.length;
        }
        setExpanded(localStorage.getItem('mpx-chart') === 'true');
        toggle.onclick = () => {
            setExpanded(box.hidden);
            localStorage.setItem('mpx-chart', String(!box.hidden));
        };
        toolbar.append(toggle);
        box.setAttribute('aria-label', calls ? 'Call overview' : 'Trajectory overview');
        const tabs = document.createElement('div');
        tabs.className = 'trace-modes';
        const summary = document.createElement('div');
        summary.className = 'trace-summary';
        const legend = document.createElement('div');
        legend.className = 'trace-legend';
        const readout = document.createElement('a');
        readout.dataset.inspectLink = 'true';
        const canvas = document.createElement('canvas');
        canvas.tabIndex = 0;
        canvas.setAttribute('role', 'slider');
        canvas.setAttribute('aria-label', calls ? 'Select call' : 'Select step');
        canvas.setAttribute('aria-valuemin', '1');
        canvas.title = 'Drag to zoom and filter range';
        box.append(tabs, summary, canvas, legend, readout);

        toolbar.after(box);

        let index = 0;
        let drag = null;
        let series;
        let keys;
        let peak;
        let gutter = 0;
        const colors = readColors();
        const ctx = canvas.getContext('2d');

        const fit = document.createElement('button');
        fit.type = 'button';
        fit.textContent = 'Reset zoom';
        fit.addEventListener('click', () => {
            zoomRange = null;
            applyFeedFilters();
            canvas.focus();
        });

        function draw() {
            const w = canvas.clientWidth;
            const h = canvas.clientHeight;
            if (!w || !series || !points.length) return;
            const scale = window.devicePixelRatio || 1;
            if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
                canvas.width = Math.round(w * scale);
                canvas.height = Math.round(h * scale);
            }
            ctx.setTransform(scale, 0, 0, scale, 0, 0);
            ctx.clearRect(0, 0, w, h);
            const activity = box.dataset.metric === 'Activity';
            const fmt = (n) =>
                box.dataset.metric === 'Latency'
                    ? elapsed(n)
                    : (box.dataset.metric === 'Cost' ? '$' : '') +
                      n.toLocaleString(undefined, { notation: 'compact', maximumSignificantDigits: 3 });
            const labels = activity ? keys : [fmt(peak), fmt(peak / 2), '0'];
            ctx.font = '11px ui-monospace, monospace';
            ctx.textBaseline = 'middle';
            gutter = Math.min(w * 0.32, Math.ceil(Math.max(...labels.map((k) => ctx.measureText(k).width))) + 14);
            const slot = (w - gutter) / points.length;
            const center = (i) => gutter + (i + 0.5) * slot;
            const y = (i) => (activity ? ((i + 0.5) * h) / labels.length : 8 + (i * (h - 16)) / 2);
            const lane = (i) => y(keys.indexOf(points[i].kind));

            labels.forEach((key, i) => {
                ctx.fillStyle = colors.grid;
                ctx.fillRect(gutter, y(i), w - gutter, 1);
                ctx.fillStyle = activity ? colors[key] || colors.muted : colors.muted;
                ctx.fillText(key, 0, y(i), gutter - 6);
            });

            ctx.fillStyle = 'rgba(255, 138, 76, 0.12)';
            const band = Math.min(64, slot);
            ctx.fillRect(center(index) - band / 2, 0, band, h);

            if (activity) {
                ctx.beginPath();
                ctx.moveTo(center(0), lane(0));
                for (let i = 1; i < points.length; i++) {
                    const mid = center(i) - slot / 2;
                    ctx.bezierCurveTo(mid, lane(i - 1), mid, lane(i), center(i), lane(i));
                }
                ctx.strokeStyle = colors.muted;
                ctx.lineWidth = 1.25;
                ctx.stroke();
            }

            for (let i = 0; i < points.length; i++) {
                const segments = series[i];
                const x = center(i);
                const width = Math.max(1.5, Math.min(28, slot * 0.72));
                let bottom = h - 8;
                for (const [name, n] of segments) {
                    ctx.fillStyle = colors[name] || colors.muted;
                    if (activity) {
                        ctx.beginPath();
                        ctx.arc(x, lane(i), Math.max(2, Math.min(i === index ? 5.5 : 3.5, slot / 2)), 0, 2 * Math.PI);
                        ctx.fill();
                    } else {
                        const height = peak ? (n / peak) * (h - 16) : 0;
                        bottom -= height;
                        ctx.fillRect(x - width / 2, bottom, width, height);
                    }
                }
                if (!activity && bottom === h - 8) {
                    ctx.fillStyle = colors.grid;
                    ctx.fillRect(x - width / 2, bottom, width, 2);
                }
            }

            if (drag && drag.moved) {
                ctx.fillStyle = 'rgba(255, 138, 76, 0.25)';
                ctx.fillRect(
                    center(Math.min(drag.from, index)) - slot / 2,
                    0,
                    (Math.abs(drag.from - index) + 1) * slot,
                    h,
                );
            }

            ctx.strokeStyle = colors.accent;
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            if (activity) ctx.arc(center(index), lane(index), 7.5, 0, 2 * Math.PI);
            else {
                ctx.moveTo(center(index), 0);
                ctx.lineTo(center(index), h);
            }
            ctx.stroke();
        }

        function select(i) {
            if (!points.length) return;
            index = Math.max(0, Math.min(points.length - 1, i));
            const p = points[index];
            let value = p.actions ? `${p.actions} tool action${p.actions === 1 ? '' : 's'}` : '';
            if (box.dataset.metric === 'Tokens') {
                value = series[index].map(([k, n]) => `${n.toLocaleString()} ${k.toLowerCase()}`).join(' / ');
            }
            if (box.dataset.metric === 'Latency') {
                value = valid(p.duration)
                    ? elapsed(p.duration) + (series[index].length === 2 ? ` · ${elapsed(p.first)} TTFT` : '')
                    : '';
            }
            if (box.dataset.metric === 'Cost') {
                value = valid(p.cost) ? money(p.cost) : '';
            }
            if (!value && box.dataset.metric !== 'Activity') value = 'Not recorded';
            readout.textContent = [p.label, p.kind, value].filter(Boolean).join(' · ');
            if (p.link) readout.href = p.link.href;
            canvas.setAttribute('aria-valuenow', String(index + 1));
            canvas.setAttribute('aria-valuetext', readout.textContent);
            draw();
        }

        function switchTo(name) {
            box.dataset.metric = name;
            for (const button of tabs.children) {
                button.setAttribute('aria-pressed', String(button.textContent === name));
            }
            series = points.map((p) => modes[name](p).filter(([, n]) => valid(n)));
            keys = [...new Set(series.flatMap((parts) => parts.map(([k]) => k)))];
            const totals = series.map((parts) => (parts.length ? parts.reduce((sum, [, n]) => sum + n, 0) : -1));
            peak = totals.reduce((max, n) => Math.max(max, n), 0);
            canvas.style.height = `${name === 'Activity' ? Math.max(56, keys.length * 20) : 76}px`;
            summary.replaceChildren();
            canvas.setAttribute('aria-valuemax', String(points.length));
            if (zoomRange) summary.append(fit);

            const jump = (text, i, cls) => {
                const a = document.createElement('a');
                if (points[i]?.link) a.href = points[i].link.href;
                a.dataset.inspectLink = 'true';
                a.title = points[i].label;
                a.textContent = text;
                a.className = cls;
                a.addEventListener('mouseenter', () => select(i));
                a.addEventListener('focus', () => select(i));
                summary.append(a);
            };
            const errors = points.filter((p) => p.kind === 'Error');
            if (errors.length) {
                jump(`${errors.length} error${errors.length === 1 ? '' : 's'}`, points.indexOf(errors[0]), 'text-failure');
            }
            if (name !== 'Activity' && keys.length) {
                const value = name === 'Latency' ? elapsed(peak) : name === 'Cost' ? money(peak) : peak.toLocaleString();
                jump(`Peak ${value}`, totals.indexOf(peak), 'text-ink');
            } else if (name === 'Activity') {
                const actions = points.reduce((sum, p) => sum + (p.actions || 0), 0);
                if (actions) {
                    jump(`${actions} tool action${actions === 1 ? '' : 's'}`, points.findIndex((p) => p.actions), 'text-role-tool');
                }
            }

            legend.replaceChildren();
            for (const key of name === 'Activity' ? [] : keys) {
                const item = document.createElement('span');
                const mark = document.createElement('i');
                mark.style.backgroundColor = colors[key] || colors.muted;
                item.append(mark, key);
                legend.append(item);
            }
            select(index);
        }

        const available = Object.keys(modes).filter((name) =>
            points.some((p) => modes[name](p).some(([, n]) => valid(n))),
        );
        for (const name of available) {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = name;
            button.addEventListener('click', () => switchTo(name));
            tabs.append(button);
        }
        box.dataset.metric = calls && available.includes('Latency') ? 'Latency' : 'Activity';

        const pointAt = (e) =>
            Math.floor(((e.offsetX - gutter) / (canvas.clientWidth - gutter)) * points.length);

        canvas.addEventListener('pointerdown', (e) => {
            if (!e.isPrimary || e.button !== 0 || e.offsetX < gutter) return;
            canvas.setPointerCapture(e.pointerId);
            select(pointAt(e));
            drag = { from: index, x: e.clientX, moved: false };
        });
        canvas.addEventListener('pointermove', (e) => {
            if (!e.isPrimary) return;
            if (drag && Math.abs(drag.x - e.clientX) > 6) drag.moved = true;
            if ((drag || e.offsetX >= gutter) && pointAt(e) !== index) select(pointAt(e));
        });
        canvas.addEventListener('pointercancel', () => {
            drag = null;
            draw();
        });
        canvas.addEventListener('pointerup', (e) => {
            if (!drag || !e.isPrimary) return;
            const { from, moved } = drag;
            drag = null;
            if (!moved) {
                if (readout.href) loadInspector(readout.href, true, canvas);
                return;
            }
            if (index !== from) {
                zoomRange = [points[Math.min(index, from)].ordinal, points[Math.max(index, from)].ordinal + 1];
                applyFeedFilters();
            } else {
                draw();
            }
        });
        canvas.addEventListener('keydown', (e) => {
            const moves = {
                ArrowLeft: index - 1,
                ArrowDown: index - 1,
                ArrowRight: index + 1,
                ArrowUp: index + 1,
                Home: 0,
                End: points.length - 1,
            };
            if (e.key === 'Enter' && readout.href) loadInspector(readout.href, true, canvas);
            if (Object.hasOwn(moves, e.key)) {
                e.preventDefault();
                select(moves[e.key]);
            }
        });
        new ResizeObserver(draw).observe(canvas);
        return {
            refresh() {
                drag = null;
                points = allPoints.filter(point => !point.row.hidden);
                toggle.disabled = !points.length;
                setExpanded(toggle.getAttribute('aria-expanded') === 'true');
                index = Math.max(0, points.findIndex(p => p.row.hasAttribute('aria-current')));
                switchTo(box.dataset.metric);
            },
            selectRow(row) { select(points.findIndex(point => point.row === row)); },
        };
    }

    const chart = traceChart(feedItems, wb.dataset.mode === 'calls');
    function restoreFilters() {
        const state = history.state || {};
        filterInput.value = state.search ?? filterInput.value;
        zoomRange = state.zoomRange || null;
        for (const btn of flagButtons) btn.setAttribute('aria-pressed', String(!!state.flags?.includes(btn.dataset.filterFlag)));
        applyFeedFilters();
    }
    restoreFilters();
    syncPanels();
    if (wb.dataset.inspecting) {
        const selected = feedItems.find(row => row.hasAttribute('aria-current'));
        if (selected) {
            inspectorOrigin = rowLink(selected);
            selected.scrollIntoView({block:'nearest'});
        }
        inspect.querySelector('h2').focus();
    }
})();
