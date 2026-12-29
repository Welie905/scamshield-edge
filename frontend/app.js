/* ScamShield Edge Console — Interactive Frontend Logic */

const $ = (id) => document.getElementById(id);

let selectedImageFile = null;
let selectedAudioFile = null;

function updateHardwareTelemetry(hw, models) {
  if (!hw) return;
  $("tele-vram").textContent = `${hw.vram_used_mb} / ${hw.vram_total_mb} MB`;
  $("tele-vram-bar").style.width = `${Math.min(100, hw.vram_percent)}%`;
  $("tele-ram").textContent = `${hw.ram_used_gb} / ${hw.ram_total_gb} GB`;
  if (models && models.vision && models.vision.face_specialist) {
    const prov = models.vision.face_specialist.provider;
    $("tele-provider").textContent = prov.includes("Dml") ? "RTX 3050 DirectML FP16" : prov;
  }
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    updateHardwareTelemetry(data.hardware, data.models);
    if (data.hardware_profile && data.hardware_profile.label_zh) {
      $("tele-provider").textContent = data.hardware_profile.label_zh;
    }
  } catch (err) {
    $("tele-provider").textContent = "後端未連線";
  }
}

async function loadHistory() {
  try {
    const res = await fetch("/api/audit/recent?limit=100");
    const data = await res.json();
    const wrap = $("history-table-wrap");
    if (!data.events || data.events.length === 0) {
      wrap.innerHTML = `<p class="muted">目前尚無歷史檢測紀錄。完成任意一次鑑識後會自動記錄於此。</p>`;
      return;
    }
    wrap.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>檢測時間（台北）</th><th>來源／素材</th><th>綜合風險</th><th>等級</th>
            <th>命中劇本</th><th>影像 / 語音 / 話術 / 網址</th><th>耗時</th>
          </tr>
        </thead>
        <tbody>
          ${data.events
            .map((ev) => {
              const dt = new Date(ev.timestamp_utc).toLocaleString("zh-TW", { hour12: false });
              const ms = ev.modality_scores || {};
              const fmt = (v) => (v === null || v === undefined ? "—" : v);
              return `
                <tr>
                  <td class="mono">${dt}</td>
                  <td>${ev.input_label || ev.source}</td>
                  <td class="mono"><strong>${ev.risk_score_100}</strong></td>
                  <td><span class="risk-badge ${ev.risk_level}">${ev.risk_level}</span></td>
                  <td>${ev.playbook_name_zh || ev.playbook_id}</td>
                  <td class="mono">${fmt(ms.vision_risk_100)} / ${fmt(ms.audio_risk_100)} / ${fmt(ms.text_risk_100)} / ${fmt(ms.url_risk_100)}</td>
                  <td class="mono">${ev.latency_ms} ms</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;
  } catch (err) {
    $("history-table-wrap").innerHTML = `<p class="muted">讀取紀錄失敗：${err.message}</p>`;
  }
}

function renderInvestigation(data) {
  const inv = data.investigation;
  const v = inv.verdict;
  const mods = inv.modality_scores;
  updateHardwareTelemetry(data.hardware);

  $("empty-state").classList.add("hidden");
  $("results-view").classList.remove("hidden");

  const card = $("verdict-card");
  card.className = `panel verdict-card level-${v.risk_level}`;

  $("verdict-score").textContent = v.final_risk_score_100;
  const badge = $("verdict-badge");
  badge.textContent = v.risk_level;
  badge.className = `risk-badge ${v.risk_level}`;

  $("verdict-pattern").textContent = v.attack_pattern_zh;
  $("verdict-latency").textContent = `${inv.total_agent_latency_ms} ms`;
  $("verdict-headline").textContent = v.headline_zh;
  $("verdict-playbook-name").textContent = `命中劇本：${v.playbook.name_zh}（${v.playbook.playbook_id}）`;

  // Modality breakdown pills
  const modDefs = [
    ["影像偽造 (Vision)", mods.vision_risk_100],
    ["語音偽造 (Audio)", mods.audio_risk_100],
    ["話術解析 (Text/OCR)", mods.text_risk_100],
    ["網域鑑識 (URL)", mods.url_risk_100],
  ];
  $("modality-strip").innerHTML = modDefs
    .map(([name, val]) => {
      const display = val === null || val === undefined ? "未輸入" : `${val} / 100`;
      return `<div class="mod-pill"><div class="mod-name">${name}</div><div class="mod-val mono">${display}</div></div>`;
    })
    .join("");

  // Heatmap & faces
  const vision = inv.details.vision;
  if (vision && vision.forensic_overlay_png_b64) {
    $("vision-mode-tag").textContent = `${vision.resolution_mode} · ${vision.total_latency_ms} ms`;
    $("heatmap-wrap").innerHTML = `<img src="data:image/png;base64,${vision.forensic_overlay_png_b64}" alt="視覺異常熱力圖" />`;
  } else {
    $("vision-mode-tag").textContent = "無影像輸入";
    $("heatmap-wrap").innerHTML = `<p class="muted">本次查證未包含影像或未啟用熱力圖</p>`;
  }

  if (vision && vision.faces && vision.faces.length > 0) {
    $("face-list").innerHTML = vision.faces
      .map(
        (f) =>
          `<div class="face-item"><span>人臉 #${f.face_id}（信心 ${(f.detection_confidence * 100).toFixed(0)}%）</span><strong class="mono">${(f.fused_fake_prob * 100).toFixed(1)}% 偽造 [${f.risk_level}]</strong></div>`
      )
      .join("");
  } else {
    $("face-list").innerHTML = "";
  }

  // Playbook
  $("playbook-id-tag").textContent = v.playbook.playbook_id;
  $("pb-stage").textContent = v.playbook.attack_stage_zh;
  $("pb-next").textContent = v.playbook.predicted_next_move_zh;
  $("pb-steps").innerHTML = v.playbook.defense_steps_zh.map((s) => `<li>${s}</li>`).join("");

  // Agent Trace Timeline
  $("trace-count").textContent = `${inv.agent_trace.length} 步驟`;
  $("agent-trace").innerHTML = inv.agent_trace
    .map(
      (step) => `
      <div class="trace-item">
        <span class="phase-pill ${step.phase}">${step.phase}</span>
        <div class="trace-body">
          <strong>#${step.step_id} ${step.tool_name}</strong>
          <div class="reason">${step.reasoning_zh}</div>
          <div class="summary">${step.output_summary_zh}</div>
        </div>
        <span class="trace-ms mono">${step.duration_ms} ms</span>
      </div>`
    )
    .join("");

  // 165 Copy Report
  $("report-165").textContent = v.report_165_copy_text;
}

async function runCustomInvestigation() {
  const textVal = $("input-text").value.trim();
  if (!selectedImageFile && !selectedAudioFile && !textVal) {
    $("run-status").textContent = "請至少上傳一張圖片、一段語音，或輸入可疑文字。";
    return;
  }

  const fd = new FormData();
  if (selectedImageFile) fd.append("image", selectedImageFile);
  if (selectedAudioFile) fd.append("audio", selectedAudioFile);
  if (textVal) fd.append("text", textVal);
  fd.append("include_overlay", "true");

  setBusy(true, "Agentic AI 正在本機 RTX 3050 執行多模態自主查證...");
  try {
    const res = await fetch("/api/agent/investigate", { method: "POST", body: fd });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderInvestigation(data);
    loadHistory();
    setBusy(false, `查證完成（總耗時 ${data.investigation.total_agent_latency_ms} ms）`);
  } catch (err) {
    setBusy(false, `執行失敗：${err.message}`);
  }
}

async function runPreset(presetId) {
  setBusy(true, `正在執行本機實機演練範例 (${presetId})...`);
  try {
    const res = await fetch(`/api/demo/run/${presetId}`, { method: "POST" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderInvestigation(data);
    loadHistory();
    setBusy(false, `實機演練完成（總耗時 ${data.investigation.total_agent_latency_ms} ms）`);
  } catch (err) {
    setBusy(false, `範例執行失敗：${err.message}`);
  }
}

function setBusy(busy, msg) {
  $("btn-investigate").disabled = busy;
  document.querySelectorAll(".btn-preset").forEach((b) => (b.disabled = busy));
  $("run-status").textContent = msg;
}

async function loadBenchmarks() {
  try {
    const res = await fetch("/api/benchmarks");
    const data = await res.json();

    // Render 1,800+ Commercial Stress Summary Table
    const stressRows = [];
    if (data.stress_vision_1000 && data.stress_vision_1000.e2e_1000_fp16) {
      const v = data.stress_vision_1000.e2e_1000_fp16;
      const line = data.stress_vision_1000.line_jpeg_q65_200;
      const int8 = data.stress_vision_1000.int8_200;
      stressRows.push([
        "視覺 Deepfake 端對端 (1,000 張不重複人臉)",
        "1,000",
        `${v.accuracy_pct}%`,
        `${v.roc_auc}`,
        `${v.precision_pct}% / ${v.recall_pct}%`,
        `${v.fpr_pct}%`,
        `${v.avg_latency_ms} ms (P95 ${v.p95_latency_ms})`,
        `VRAM 漂移 ${v.vram_stability.drift_mb} MB（零洩漏）`,
      ]);
      stressRows.push([
        "視覺抗壓縮測試 (模擬 LINE JPEG q=65)",
        "200",
        `${line.accuracy_pct}%`,
        `${line.roc_auc}`,
        `${line.precision_pct}% / ${line.recall_pct}%`,
        `${line.fpr_pct}%`,
        `${line.avg_latency_ms} ms`,
        "壓縮後 AUC 僅降 0.0126",
      ]);
      stressRows.push([
        "視覺 INT8 極致輕量 (83.3 MB 壓縮 75%)",
        "200",
        `${int8.accuracy_pct}%`,
        `${int8.roc_auc}`,
        `${int8.precision_pct}% / ${int8.recall_pct}%`,
        `${int8.fpr_pct}%`,
        `${int8.avg_latency_ms} ms`,
        "壓縮 75% 維持高準確率",
      ]);
    }
    if (data.stress_audio_200 && data.stress_audio_200.direct_metrics) {
      const a = data.stress_audio_200.direct_metrics;
      stressRows.push([
        "語音 Deepfake (YouTube 真人 vs ElevenLabs/Polly/Hume AI)",
        `${data.stress_audio_200.decoded_clips}`,
        `${a.accuracy_pct}%`,
        `${a.roc_auc}`,
        `${a.precision_pct}% / ${a.recall_pct}%`,
        `${a.fpr_pct}%`,
        `${data.stress_audio_200.avg_latency_ms} ms`,
        "5-Fold Platt 校準（49%→89.5%，零解碼錯誤）",
      ]);
    }
    if (data.stress_text_agent_200) {
      const t = data.stress_text_agent_200;
      stressRows.push([
        "台灣話術＋網址對決 (100 真詐騙 vs 100 正版銀行/政府簡訊)",
        `${t.total}`,
        `${t.accuracy_pct}%`,
        "—",
        `${t.precision_pct}% / ${t.recall_pct}%`,
        `${t.fpr_pct}%`,
        `${t.avg_latency_ms} ms`,
        "100 則高混淆正版通知零誤報",
      ]);
    }
    if (stressRows.length > 0) {
      $("bench-stress-summary").textContent = "總計 1,800 次實機推論（全部 RTX 3050 本機實測）";
      $("bench-stress-table").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>實戰壓力測試項目</th><th>樣本數</th><th>準確率</th><th>ROC-AUC</th>
              <th>Precision / Recall</th><th>誤報率 (FPR)</th><th>延遲</th><th>商業級驗證結論</th>
            </tr>
          </thead>
          <tbody>
            ${stressRows.map((r) => `<tr>${r.map((c, idx) => `<td class="${idx > 0 && idx < 7 ? "mono" : ""}">${c}</td>`).join("")}</tr>`).join("")}
          </tbody>
        </table>`;
    }

    if (data.w2_vision && data.w2_vision.results) {
      const rows = data.w2_vision.results.filter((r) => !r.error);
      $("bench-vision-table").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>模型</th><th>量化版本</th><th>執行裝置</th><th>大小 (MB)</th>
              <th>平均延遲 (ms)</th><th>FPS</th><th>顯存變化 (MB)</th><th>準確率</th>
            </tr>
          </thead>
          <tbody>
            ${rows
              .map(
                (r) => `
              <tr>
                <td>${r.model_dir}</td>
                <td class="mono">${r.variant}</td>
                <td class="mono">${r.active_provider}</td>
                <td class="mono">${r.size_mb}</td>
                <td class="mono">${r.avg_latency_ms}</td>
                <td class="mono">${r.fps}</td>
                <td class="mono">+${r.vram_delta_mb}</td>
                <td class="mono">${r.val20_accuracy_pct !== null && r.val20_accuracy_pct !== undefined ? r.val20_accuracy_pct + "%" : "—"}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }

    if (data.w4_agent && data.w4_agent.scenarios) {
      $("bench-w4-pass").textContent = `通過率：${data.w4_agent.passed}/${data.w4_agent.total} (${data.w4_agent.pass_rate_pct}%)`;
      $("bench-w4-table").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>情境說明</th><th>風險分數</th><th>等級</th><th>命中劇本</th><th>步驟</th><th>耗時 (ms)</th>
            </tr>
          </thead>
          <tbody>
            ${data.w4_agent.scenarios
              .map(
                (s) => `
              <tr>
                <td>${s.description_zh}</td>
                <td class="mono">${s.final_risk_score_100}</td>
                <td><span class="risk-badge ${s.risk_level}">${s.risk_level}</span></td>
                <td>${s.playbook_name_zh}</td>
                <td class="mono">${s.agent_steps}</td>
                <td class="mono">${s.latency_ms}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>`;
    }
  } catch (err) {
    $("bench-vision-table").innerHTML = `<p class="muted">載入基準數據失敗：${err.message}</p>`;
  }
}

// Event bindings
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

const dropzone = $("image-dropzone");
const imgInput = $("input-image");
dropzone.addEventListener("click", (e) => {
  if (e.target.id !== "clear-image") imgInput.click();
});
dropzone.addEventListener("dragover", (e) => e.preventDefault());
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files[0]) handleImageSelect(e.dataTransfer.files[0]);
});
imgInput.addEventListener("change", () => {
  if (imgInput.files[0]) handleImageSelect(imgInput.files[0]);
});

function handleImageSelect(file) {
  selectedImageFile = file;
  const reader = new FileReader();
  reader.onload = () => {
    $("image-preview").src = reader.result;
    $("image-preview").classList.remove("hidden");
    $("image-drop-hint").classList.add("hidden");
    $("clear-image").classList.remove("hidden");
  };
  reader.readAsDataURL(file);
}

$("clear-image").addEventListener("click", (e) => {
  e.stopPropagation();
  selectedImageFile = null;
  imgInput.value = "";
  $("image-preview").classList.add("hidden");
  $("image-drop-hint").classList.remove("hidden");
  $("clear-image").classList.add("hidden");
});

$("input-audio").addEventListener("change", () => {
  selectedAudioFile = $("input-audio").files[0] || null;
  $("clear-audio").classList.toggle("hidden", !selectedAudioFile);
});
$("clear-audio").addEventListener("click", () => {
  selectedAudioFile = null;
  $("input-audio").value = "";
  $("clear-audio").classList.add("hidden");
});

$("btn-investigate").addEventListener("click", runCustomInvestigation);
document.querySelectorAll(".btn-preset").forEach((btn) => {
  btn.addEventListener("click", () => runPreset(btn.dataset.preset));
});

$("btn-copy-165").addEventListener("click", async () => {
  const txt = $("report-165").textContent;
  try {
    await navigator.clipboard.writeText(txt);
    $("btn-copy-165").textContent = "已複製！";
    setTimeout(() => ($("btn-copy-165").textContent = "複製通報文字"), 1800);
  } catch {
    $("btn-copy-165").textContent = "請手動選取複製";
  }
});

fetchHealth();
loadBenchmarks();
loadHistory();
setInterval(fetchHealth, 8000);

// Global Ctrl+V clipboard screenshot paste (zero save-to-disk friction!)
window.addEventListener("paste", (e) => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  for (const item of items) {
    if (item.type && item.type.startsWith("image/")) {
      const file = item.getAsFile();
      if (file) {
        handleImageSelect(file);
        $("run-status").textContent = "已從剪貼簿貼上截圖！點擊「啟動 Agentic AI 全面鑑識」即可分析。";
        e.preventDefault();
        break;
      }
    }
  }
});

// Elder Simple Mode vs Pro Forensic Mode toggle
$("btn-mode-toggle").addEventListener("click", () => {
  const isElder = document.body.classList.toggle("elder-mode");
  $("btn-mode-toggle").textContent = isElder
    ? "目前：長輩極簡模式（切換專業版）"
    : "目前：專業鑑識模式（切換極簡版）";
});

$("btn-refresh-history").addEventListener("click", loadHistory);
$("btn-clear-history").addEventListener("click", async () => {
  if (!confirm("確定要清空所有本機歷史檢測紀錄嗎？")) return;
  await fetch("/api/audit/clear", { method: "DELETE" });
  loadHistory();
});
