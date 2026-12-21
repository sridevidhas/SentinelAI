(() => {
  const modal = document.getElementById("modal");
  const player = document.getElementById("player");
  const title = document.getElementById("modalTitle");

  function close() {
    player.pause();
    player.removeAttribute("src");
    player.load();
    modal.classList.remove("open");
  }

  document.querySelectorAll("[data-play]").forEach((btn) => {
    btn.addEventListener("click", () => {
      title.textContent = btn.dataset.title;     // textContent: no HTML injection
      player.src = btn.dataset.play;
      modal.classList.add("open");
      player.play().catch(() => {});
    });
  });
  document.getElementById("closeModal").addEventListener("click", close);
  modal.addEventListener("click", (e) => { if (e.target === modal) close(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
})();
