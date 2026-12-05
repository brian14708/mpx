for (const disclosure of document.querySelectorAll("[data-body-preview]")) {
    const status = disclosure.querySelector('[role="status"]');
    const body = disclosure.querySelector("pre");
    let loading = false;
    let loaded = false;

    async function loadPreview() {
        if (!disclosure.open || loading || loaded) return;
        loading = true;
        status.hidden = false;
        status.textContent = "Loading body…";
        try {
            const response = await fetch(disclosure.dataset.bodyPreview);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const { text, complete, truncated } = await response.json();
            const notices = [];
            if (!complete) notices.push("Capture ended before the body was complete.");
            if (text === null) {
                notices.push("Binary or non-UTF-8 body.");
            } else if (text === "" && complete) {
                notices.push("Empty body.");
            } else if (text) {
                body.textContent = text;
                body.hidden = false;
                if (truncated) notices.push("Showing up to the first 64 KiB of captured text.");
            }
            status.textContent = notices.join(" ");
            status.hidden = notices.length === 0;
            loaded = true;
        } catch {
            status.textContent = "Could not load the body. Reopen to retry.";
        } finally {
            loading = false;
        }
    }

    disclosure.addEventListener("toggle", loadPreview);
    loadPreview();
}
