(function () {
    function icon(button, symbol, label) {
        button.title = label;
        button.setAttribute('aria-label', label);
        button.classList.add('icon-btn');
        button.textContent = symbol;
    }

    function enhanceControls(container) {
        const symbols = {
            '[data-copy], [data-copy-pre]': '⧉',
            '[data-offset="-1"]': '‹',
            '[data-offset="1"]': '›',
            '[data-inspect-wide]': '↔',
            '[data-inspect-close], [data-mobile-close]': '×',
        };
        for (const [selector, symbol] of Object.entries(symbols)) {
            for (const el of container.querySelectorAll(selector)) {
                icon(el, symbol, el.title || el.getAttribute('aria-label') || el.textContent);
                const key = el.getAttribute('aria-keyshortcuts');
                if (key) el.title += ' (' + key + ')';
            }
        }
        localizeRecordedTimes(container);
    }

    function copyButton(id) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'copy-btn';
        if (id == null) button.dataset.copyPre = 'true';
        else button.dataset.copy = id;
        icon(button, '⧉', id == null ? 'Copy' : 'Copy ID');
        return button;
    }

    window.mpxUI = { enhanceControls, copyButton };
    enhanceControls(document);

    const notice = document.createElement('div');
    notice.className = 'copy-notice';
    notice.setAttribute('role', 'status');
    document.body.append(notice);
    let dismiss;
    function feedback(message) {
        clearTimeout(dismiss);
        notice.textContent = message;
        dismiss = setTimeout(() => notice.textContent = '', 1800);
    }
    const filters = document.querySelector('.advanced');
    if (filters && matchMedia('(min-width:1024px)').matches) filters.open = true;
    for (const link of document.querySelectorAll('.table-id-link, a.table-sub')) {
        const id = link.textContent;
        if (id.length <= 14) continue;
        link.title = id;
        link.setAttribute('aria-label', id);
        link.textContent = `${id.slice(0, 8)}…${id.slice(-4)}`;
        const wrap = document.createElement('div');
        wrap.className = 'id-line';
        link.replaceWith(wrap);
        wrap.append(link, copyButton(id));
    }

    document.addEventListener('click', async (event) => {
        const row = event.target.closest('.data-table tbody tr');
        if (row && !event.target.closest('a,button') && !window.getSelection().toString()) {
            const link = row.querySelector('.table-id-link');
            if (link && (event.metaKey || event.ctrlKey)) window.open(link.href, '_blank', 'noopener');
            else link?.click();
            return;
        }
        const copyBtn = event.target.closest('[data-copy], [data-copy-pre]');
        if (!copyBtn) return;
        const text = copyBtn.dataset.copy ?? copyBtn.closest('.code-box, .md-code-wrap')?.querySelector('pre')?.textContent;
        if (text == null) return;
        try {
            await navigator.clipboard.writeText(text);
            feedback('Copied');
        } catch {
            feedback('Clipboard unavailable');
        }
    });

    function localizeRecordedTimes(container) {
        const twoDigits = (number) => String(number).padStart(2, '0');
        for (const time of container.querySelectorAll('time.recorded-time')) {
            const utc = time.dateTime;
            if (!utc) continue;
            // Parse to whole seconds so the stored subsecond precision survives.
            const local = new Date(`${utc.slice(0, 19)}Z`);
            if (Number.isNaN(local.getTime())) continue;

            const clock = [local.getHours(), local.getMinutes(), local.getSeconds()].map(twoDigits).join(':');
            const date = [local.getFullYear(), twoDigits(local.getMonth() + 1), twoDigits(local.getDate())].join('-');
            const offset = -local.getTimezoneOffset();
            const magnitude = Math.abs(offset);
            const zone = offset === 0
                ? 'UTC'
                : `${offset < 0 ? '-' : '+'}${twoDigits(Math.floor(magnitude / 60))}:${twoDigits(magnitude % 60)}`;
            const compact = time.hasAttribute('data-compact');
            if (time.firstElementChild) {
                time.firstElementChild.textContent = compact ? clock : clock + utc.slice(19, -1);
            }
            if (time.lastElementChild) {
                time.lastElementChild.textContent = compact ? date : `${date} ${zone}`;
            }
            time.title = `${date} ${clock}${utc.slice(19, -1)} ${zone}`;
        }
    }

})();
