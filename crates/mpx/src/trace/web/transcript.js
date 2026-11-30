(() => {
    for (const toggle of document.querySelectorAll(".message-text-toggle")) {
        const text = document.getElementById(toggle.getAttribute("aria-controls"));
        if (!text) continue;

        function setExpanded(expanded) {
            text.toggleAttribute("data-collapsed", !expanded);
            toggle.setAttribute("aria-expanded", String(expanded));
            toggle.textContent = expanded ? "Show less" : "Show more";
        }

        setExpanded(false);
        toggle.hidden = false;
        toggle.addEventListener("click", () => {
            const expanding = toggle.getAttribute("aria-expanded") === "false";
            setExpanded(expanding);
            if (!expanding) {
                text.parentElement.scrollIntoView({ block: "nearest", behavior: "instant" });
            }
        });
    }

    for (const button of document.querySelectorAll(".tool-output-collapse")) {
        const output = button.closest("details");
        const summary = output.querySelector("summary");
        button.hidden = false;
        button.addEventListener("click", () => {
            output.open = false;
            summary.focus({ preventScroll: true });
            output.parentElement.scrollIntoView({ block: "nearest", behavior: "instant" });
        });
    }

    const switcher = document.querySelector(".transcript-switcher");
    if (!switcher) return;

    const desktop = window.matchMedia("(min-width: 64rem)");
    function updateSwitcher() {
        switcher.open = desktop.matches;
        for (const link of switcher.querySelectorAll(".transcript-switcher-link")) {
            link.hash = desktop.matches ? "" : "conversation-messages";
        }
    }
    desktop.addEventListener("change", updateSwitcher);
    updateSwitcher();

    switcher.addEventListener("click", (event) => {
        if (!desktop.matches && event.target.closest(".transcript-switcher-link")) {
            switcher.open = false;
        }
    });
})();
