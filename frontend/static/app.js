/**
 * SignLens — Client-side logic
 * Polls /api/status for prediction updates and handles button / keyboard actions.
 */

(function () {
    "use strict";

    // ---- DOM references ----
    const predictionLetter = document.getElementById("prediction-letter");
    const predictionPulse  = document.getElementById("prediction-pulse");
    const confidenceValue  = document.getElementById("confidence-value");
    const confidenceBar    = document.getElementById("confidence-bar");
    const textContent      = document.getElementById("text-content");
    const charCount        = document.getElementById("char-count");
    const statusDot        = document.getElementById("status-dot");
    const statusText       = document.getElementById("status-text");

    const btnAdd       = document.getElementById("btn-add");
    const btnSpace     = document.getElementById("btn-space");
    const btnBackspace = document.getElementById("btn-backspace");
    const btnClear     = document.getElementById("btn-clear");
    const btnSpeak     = document.getElementById("btn-speak");

    // ---- State ----
    let lastPrediction = "";
    let isConnected = false;
    let pollInterval = null;

    // ---- Helpers ----
    function flashButton(btn) {
        btn.classList.remove("flash");
        void btn.offsetWidth; // force reflow
        btn.classList.add("flash");
        setTimeout(() => btn.classList.remove("flash"), 300);
    }

    function showLetterToast(letter) {
        const toast = document.createElement("div");
        toast.className = "letter-toast";
        toast.textContent = letter;
        document.body.appendChild(toast);
        setTimeout(() => toast.remove(), 650);
    }

    function updateText(text) {
        textContent.textContent = text;
        if (charCount) charCount.textContent = text.length;

        // Toggle placeholder visibility
        const placeholder = document.getElementById("text-placeholder");
        if (placeholder) {
            placeholder.style.display = text.length > 0 ? "none" : "inline";
        }

        // Auto-scroll the text display to bottom
        const display = document.getElementById("text-display");
        display.scrollTop = display.scrollHeight;
    }

    function setConfidence(conf) {
        const val = conf.toFixed(2);
        confidenceValue.textContent = "(" + val + ")";

        // Also update hidden bar for compatibility
        if (confidenceBar) {
            const pct = Math.round(conf * 100);
            confidenceBar.style.width = pct + "%";
            confidenceBar.classList.remove("high", "medium", "low");
            if (pct >= 75) confidenceBar.classList.add("high");
            else if (pct >= 50) confidenceBar.classList.add("medium");
            else confidenceBar.classList.add("low");
        }
    }

    function setPrediction(pred) {
        if (pred && pred !== "—") {
            predictionLetter.textContent = pred;
            predictionLetter.classList.add("active");
            predictionPulse.classList.add("active");
        } else {
            predictionLetter.textContent = "—";
            predictionLetter.classList.remove("active");
            predictionPulse.classList.remove("active");
        }
        lastPrediction = pred;
    }

    function setConnected(connected) {
        if (connected === isConnected) return;
        isConnected = connected;
        if (connected) {
            statusDot.classList.add("connected");
            statusText.textContent = "Connected";
        } else {
            statusDot.classList.remove("connected");
            statusText.textContent = "Reconnecting...";
        }
    }

    // ---- API calls ----
    async function fetchStatus() {
        try {
            const res = await fetch("/api/status");
            if (!res.ok) throw new Error("Status fetch failed");
            const data = await res.json();

            setPrediction(data.prediction || "");
            setConfidence(data.confidence || 0);
            updateText(data.text || "");
            setConnected(true);
        } catch (e) {
            setConnected(false);
        }
    }

    async function postAction(endpoint) {
        try {
            const res = await fetch(endpoint, { method: "POST" });
            if (!res.ok) throw new Error("Action failed");
            const data = await res.json();
            if (data.text !== undefined) {
                updateText(data.text);
            }
            return data;
        } catch (e) {
            console.error("Action error:", e);
            return null;
        }
    }

    // ---- Button handlers ----
    btnAdd.addEventListener("click", async () => {
        flashButton(btnAdd);
        const data = await postAction("/api/add_letter");
        if (data && lastPrediction) {
            showLetterToast(lastPrediction);
        }
    });

    btnSpace.addEventListener("click", () => {
        flashButton(btnSpace);
        postAction("/api/space");
    });

    btnBackspace.addEventListener("click", () => {
        flashButton(btnBackspace);
        postAction("/api/backspace");
    });

    btnClear.addEventListener("click", () => {
        flashButton(btnClear);
        postAction("/api/clear");
    });

    btnSpeak.addEventListener("click", () => {
        flashButton(btnSpeak);
        postAction("/api/speak");
    });

    // ---- Keyboard shortcuts ----
    document.addEventListener("keydown", (e) => {
        // Don't trigger shortcuts if user is typing in an input/textarea
        if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;

        switch (e.key) {
            case " ":
                e.preventDefault();
                btnAdd.click();
                break;
            case "Tab":
                e.preventDefault();
                btnSpace.click();
                break;
            case "Backspace":
                e.preventDefault();
                btnBackspace.click();
                break;
            case "c":
            case "C":
                e.preventDefault();
                btnClear.click();
                break;
        }
    });

    // ---- Polling ----
    function startPolling() {
        // Initial fetch
        fetchStatus();
        // Poll every 200ms for low-latency UI updates
        pollInterval = setInterval(fetchStatus, 200);
    }

    // ---- Init ----
    startPolling();

    // Mark connected once the video feed loads
    const videoFeed = document.getElementById("video-feed");
    videoFeed.addEventListener("load", () => setConnected(true));
    videoFeed.addEventListener("error", () => setConnected(false));

})();
