window.glacierVision = (() => {
    let shortcutHandler = null;

    function setZoom(percent) {
        const clamped = Math.max(75, Math.min(175, Number(percent) || 100));
        document.documentElement.style.setProperty("--gv-zoom", (clamped / 100).toString());
    }

    function setTheme(theme) {
        const resolved = theme === "light" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", resolved);
    }

    function registerShortcuts(dotNetRef) {
        unregisterShortcuts();
        shortcutHandler = (e) => {
            if (!dotNetRef) return;
            const tag = (e.target && e.target.tagName ? e.target.tagName : "").toLowerCase();
            const isTyping = tag === "input" || tag === "textarea" || tag === "select";

            if (e.key === "F1" || (!isTyping && e.key === "?")) {
                e.preventDefault();
                dotNetRef.invokeMethodAsync("OnVisionShortcut", "toggle-help");
            } else if (e.key === "Escape") {
                dotNetRef.invokeMethodAsync("OnVisionShortcut", "escape");
            } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "d") {
                e.preventDefault();
                dotNetRef.invokeMethodAsync("OnVisionShortcut", "toggle-theme");
            } else if (!isTyping && !e.ctrlKey && !e.metaKey) {
                if (e.key === "1") dotNetRef.invokeMethodAsync("OnVisionShortcut", "view-split");
                else if (e.key === "2") dotNetRef.invokeMethodAsync("OnVisionShortcut", "view-side");
                else if (e.key === "3") dotNetRef.invokeMethodAsync("OnVisionShortcut", "view-overlay");
                else if (e.key.toLowerCase() === "t") dotNetRef.invokeMethodAsync("OnVisionShortcut", "toggle-theme");
            }
        };
        window.addEventListener("keydown", shortcutHandler, true);
    }

    function unregisterShortcuts() {
        if (shortcutHandler) {
            window.removeEventListener("keydown", shortcutHandler, true);
            shortcutHandler = null;
        }
    }

    return {
        setZoom,
        setTheme,
        registerShortcuts,
        unregisterShortcuts
    };
})();
