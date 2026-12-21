(() => {
  const root = document.getElementById("live");
  const img = document.getElementById("stream");
  const placeholder = document.getElementById("placeholder");
  const monitor = document.getElementById("monitor");
  const banner = document.getElementById("banner");
  const bannerText = document.getElementById("bannerText");
  const statusEl = document.getElementById("status");
  const muteBtn = document.getElementById("muteBtn");

  const siren = new Audio(root.dataset.audio);
  siren.loop = true;
  let muted = false;
  let active = false;
  let timer = null;
  let lastProblem = "";

  function setAlert(on, type) {
    monitor.classList.toggle("alert", on);
    banner.style.display = on ? "block" : "none";
    if (on) bannerText.textContent = (type ? type.toUpperCase() : "THREAT") + " DETECTED";
    if (on && !muted) siren.play().catch(() => {});
    else siren.pause();
  }

  function setStatus(text, cls) {
    statusEl.textContent = text;
    statusEl.className = "pill " + (cls || "");
  }

  async function poll() {
    if (!active) return;
    try {
      const res = await fetch(root.dataset.status, { credentials: "same-origin" });
      const s = await res.json();
      if (s.status === "error" || s.status === "offline") {
        lastProblem = s.error || s.status;
        setStatus(lastProblem, s.status);
      } else if (s.status === "stopped" && lastProblem) {
        setStatus(lastProblem, "offline");     // keep showing why the stream ended
      } else {
        lastProblem = "";
        let text = s.status;
        if (s.status === "live") {
          text += " · " + s.fps + " fps";
          text += s.violence_score === null || s.violence_score === undefined
            ? " · violence: warming up"
            : " · violence " + s.violence_score;
        }
        setStatus(text, s.status === "live" ? "live" : "");
      }
      setAlert(s.alert, s.alert_type);
    } catch (_) {
      setStatus("status check failed", "offline");
    }
  }

  function start() {
    if (active) return;
    active = true;
    img.src = root.dataset.feed + "?t=" + Date.now();
    img.style.display = "block";
    placeholder.style.display = "none";
    setStatus("starting…");
    timer = setInterval(poll, 1000);
  }

  function stop() {
    active = false;
    lastProblem = "";
    clearInterval(timer);
    img.removeAttribute("src");           // closes the HTTP stream -> server frees the camera
    img.style.display = "none";
    placeholder.style.display = "block";
    setAlert(false);
    setStatus("idle");
  }

  document.getElementById("startBtn").addEventListener("click", start);
  document.getElementById("stopBtn").addEventListener("click", stop);
  muteBtn.addEventListener("click", () => {
    muted = !muted;
    muteBtn.textContent = muted ? "🔕 Sound off" : "🔔 Sound on";
    if (muted) siren.pause();
  });
  window.addEventListener("beforeunload", stop);
})();
