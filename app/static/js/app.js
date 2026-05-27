White.ready(() => {
  const metrics = window.CareerLensMetrics || [];
  const chartTarget = White.select("#modelChart");

  if (chartTarget && metrics.length && window.Chart) {
    new Chart(chartTarget, {
      type: "bar",
      data: {
        labels: metrics.map((item) => item.name),
        datasets: [
          {
            label: "Accuracy %",
            data: metrics.map((item) => Number(item.accuracy_percent || 0).toFixed(2)),
            backgroundColor: ["#2563eb", "#14b8a6", "#f97316", "#7c3aed", "#0f172a"],
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          y: { beginAtZero: true, grid: { color: "#e5e7eb" } },
          x: { grid: { display: false } },
        },
      },
    });
  }

  const refreshStatus = async () => {
    try {
      const response = await fetch("/api/status");
      const status = await response.json();
      White.text("#api-status", status.api_status[0].toUpperCase() + status.api_status.slice(1));
      White.text("#prediction-count", status.prediction_count);
    } catch (error) {
      White.text("#api-status", "Offline");
    }
  };

  if (White.select("#api-status")) {
    refreshStatus();
    setInterval(refreshStatus, 15000);
  }
});
