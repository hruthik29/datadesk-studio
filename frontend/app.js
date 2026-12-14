
function renderAgentWorkflowSteps(steps) {
  if (!steps || !steps.length) return "";
  const items = steps.map((s) => {
    const icon = s.status === "completed" ? "✓" : s.status === "error" ? "⚠" : "⚡";
    const statusClass = s.status || "completed";
    return `<span class="step-pill ${statusClass}">${icon} ${escapeHtml(s.label || s.step)}</span>`;
  }).join("");
  return `<div class="agent-workflow-tracker">${items}</div>`;
}

//const BACKEND_URL = window.DATADESK_BACKEND_URL || "http://127.0.0.1:5501";
const BACKEND_URL = window.DATADESK_BACKEND_URL || ""; //QC added
function apiUrl(path) {
  if (/^https?:\/\//i.test(path)) {
    return path;
  }
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${BACKEND_URL}${normalizedPath}`;
}

const fileInput = document.querySelector("#fileInput");
const dropZone = document.querySelector("#dropZone");
const fileMeta = document.querySelector("#fileMeta");
const sourceList = document.querySelector("#sourceList");
const rowCount = document.querySelector("#rowCount");
const columnCount = document.querySelector("#columnCount");
const numericCount = document.querySelector("#numericCount");
const missingCount = document.querySelector("#missingCount");
const columnTable = document.querySelector("#columnTable");
const columnSelector = document.querySelector("#columnSelector");
const selectedColumnName = document.querySelector("#selectedColumnName");
const statsList = document.querySelector("#statsList");
const insightList = document.querySelector("#insightList");
const previewTable = document.querySelector("#previewTable");
const chartTitle = document.querySelector("#chartTitle");
const chartCanvas = document.querySelector("#mainChart");
const chartEmpty = document.querySelector("#chartEmpty");
const chartContext = chartCanvas.getContext("2d");
const workspace = document.querySelector("#workspace");
const assistantForm = document.querySelector("#assistantForm");
const assistantInput = document.querySelector("#assistantInput");
const assistantThread = document.querySelector("#assistantThread");
const metadataLayerButton = document.querySelector("#metadataLayerButton");
const metadataLayerInput = document.querySelector("#metadataLayerInput");
const workflowButtons = document.querySelectorAll("[data-workflow]");
const workflowOutput = document.querySelector("#workflowOutput");
const studioResult = document.querySelector("#studioResult");
const centerTitle = document.querySelector("#centerTitle");
const centerViewButtons = document.querySelectorAll("[data-center-view]");
const centerViewPanels = document.querySelectorAll("[data-view-panel]");
const panelControlButtons = document.querySelectorAll("[data-panel-control]");
const restorePanelButtons = document.querySelectorAll("[data-restore-panel]");
const resizeHandles = document.querySelectorAll("[data-resize-handle]");
const streamUrlInput = document.querySelector("#streamUrlInput");
const connectStreamButton = document.querySelector("#connectStreamButton");
const disconnectStreamButton = document.querySelector("#disconnectStreamButton");
const streamStatus = document.querySelector("#streamStatus");
const streamList = document.querySelector("#streamList");
const activeTarget = document.querySelector("#activeTarget");
const aiHealth = document.querySelector("#aiHealth");
const ragSessionId = sessionStorage.getItem("datadesk-rag-session")
  || (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`);
sessionStorage.setItem("datadesk-rag-session", ragSessionId);

const workflowActions = {
  reckoning: {
    label: "Data Exploration and Wrangling",
    actions: [
      { label: "Run Wrangling", action: "run_data_reckoning" },
    ],
  },
  storage: {
    label: "Database Architecture and Implementation",
    actions: [
      { label: "HDFS Uploading", action: "hdfs_uploading" },
      { label: "Schema", action: "schema_design" },
      { label: "Populate DB", action: "populate_database" },
      { label: "Query", action: "query" },
    ],
  },
  distributed: {
    label: "Distributed Processing and Pipelines",
    actions: [
      { label: "Feature Engineering (General)", action: "distributed_processing" },
      { label: "Feature Engineering of Healthcare DB", action: "heathcareDB_distributed_processing" },
    ],
  },
  prediction: {
    label: "AI and Machine Learning",
    actions: [
      { label: "Classification", action: "classification" },
      { label: "Regression", action: "regression" },
      //{ label: "Clustering", action: "clustering", isPlaceholder: true },
      //{ label: "Transformer", action: "transformer", isPlaceholder: true },
      { label: "RAG", action: "rag" },
    ],
  },
  aiApplications: {
    label: "AI Applications",
    actions: [ 
      { label: "Healthcare Prediction", action: "healthcare_prediction" },
      //{ label: "Recommendation", action: "recommendation", isPlaceholder: true },
      //{ label: "Prediction", action: "ai_prediction", isPlaceholder: true },
      //{ label: "Search", action: "search", isPlaceholder: true },
      //{ label: "Agentic AI", action: "agentic_ai", isPlaceholder: true },
    ],
  },
  vectordb: {
    label: "Vector Database & Knowledge Plane",
    actions: [
      { label: "Vector DB Status & Metrics", action: "vectordb_status" },
      { label: "Test ANN Similarity Search", action: "vectordb_search_test" },
      { label: "Re-index Active Dataset", action: "vectordb_reindex" },
      { label: "Purge Vector Database", action: "vectordb_purge" },
    ],
  },
};

let activeDataset = {
  headers: [],
  rows: [],
  profiles: [],
  missingTotal: 0,
};
let uploadedSources = [];
let activeFilename = "dataset_for_students.csv";
let activeWorkflowDataset = "dataset_for_students.csv";
let activeWorkflowLabel = "default dataset";
let streamConnection = null;
let streamedRecords = [];
let allStreamedRecords = [];
let streamErrorCount = 0;
let currentStreamSessionId = "";
let uploadSyncPromises = [];
let activeResizeHandle = null;
let resizeStartX = 0;
let resizeStartColumns = { sources: 300, studio: 300 };

fileInput.addEventListener("change", (event) => {
  loadFiles([...event.target.files]);
  fileInput.value = "";
});

metadataLayerButton?.addEventListener("click", () => {
  metadataLayerInput?.click();
});

metadataLayerInput?.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;
  await uploadMetadataLayer(file);
});

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", (event) => {
  loadFiles([...event.dataTransfer.files]);
});

columnSelector.addEventListener("change", () => {
  renderSelectedColumn(columnSelector.value);
});

// Markdown formatter for RAG Chatbot messages
function formatMarkdown(text) {
  if (!text) return "";
  
  // Format tables first
  const lines = escapeHtml(text).split("\n");
  let inTable = false;
  let formattedLines = [];
  
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (line.startsWith("|") && line.endsWith("|")) {
      const cells = line.split("|").slice(1, -1).map(c => c.trim());
      if (!inTable) {
        inTable = true;
        formattedLines.push(`<div class="table-wrap"><table class="chat-table"><thead><tr>${cells.map(c => `<th>${c}</th>`).join("")}</tr></thead><tbody>`);
      } else if (line.includes("---")) {
        // Divider row, skip
        continue;
      } else {
        formattedLines.push(`<tr>${cells.map(c => `<td>${c}</td>`).join("")}</tr>`);
      }
    } else {
      if (inTable) {
        inTable = false;
        formattedLines.push("</tbody></table></div>");
      }
      formattedLines.push(line);
    }
  }
  if (inTable) {
    formattedLines.push("</tbody></table></div>");
  }
  
  let html = formattedLines.join("\n");

  // Clean citation tags (e.g. [S1], [S2], [M1], [[S1]...]) for a clean ChatGPT-style reading experience
  html = html.replace(/\[\[?(?:S|M|D)\d+\]?(?:\s*`[^`]+`)?\]/g, "");
  html = html.replace(/\s{2,}/g, " ");
  
  // Code blocks: ```python ... ```
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
    return `<pre class="chat-code-block"><code class="language-${lang || "text"}">${code.trim()}</code></pre>`;
  });
  
  // Inline code: `code`
  html = html.replace(/`([^`]+)`/g, '<code class="chat-inline-code">$1</code>');
  
  // Bold text: **text**
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  
  // Lists
  html = html.replace(/^\s*-\s+(.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
  
  // Linebreaks
  return html.replace(/\n\n/g, "<p></p>").replace(/\n/g, "<br>");
}

async function uploadMetadataLayer(file) {
  const activeFile = activeWorkflowDataset || activeFilename;
  const emptyState = assistantThread.querySelector(".assistant-empty");
  if (emptyState) emptyState.remove();

  const assistantMsgId = `metadata-msg-${Date.now()}`;
  assistantThread.insertAdjacentHTML("beforeend", `
    <div class="assistant-message user-chat-message">
      <strong>You</strong>
      <p>Adding metadata layer: ${escapeHtml(file.name)}</p>
    </div>
    <div class="assistant-message assistant-chat-message thinking" id="${assistantMsgId}">
      <strong>Assistant</strong>
      <div class="thinking-dots"><span></span><span></span><span></span></div>
    </div>
  `);
  assistantThread.scrollTop = assistantThread.scrollHeight;
  if (metadataLayerButton) {
    metadataLayerButton.disabled = true;
    metadataLayerButton.textContent = "Adding metadata...";
  }

  try {
    const body = new FormData();
    body.append("file", file);
    body.append("active_file", activeFile);
    const response = await fetch(apiUrl("/api/metadata-layer"), {
      method: "POST",
      body,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.message || `Metadata upload failed (${response.status})`);
    }
    const bubble = document.getElementById(assistantMsgId);
    if (bubble) {
      bubble.classList.remove("thinking");
      bubble.innerHTML = `
        <strong>Assistant</strong>
        <div class="chat-route">Route: metadata layer</div>
        <div class="chat-reply-content">${formatMarkdown(payload.message || "Metadata layer added.")}</div>
        <div class="chat-source-list">${renderSourceCards([{
          citation: "M1",
          filename: payload.metadata_filename,
          location: `Metadata for ${payload.dataset_filename}`,
          relevance_score: 1
        }])}</div>
      `;
    }
    refreshIndexStatus();
  } catch (error) {
    const bubble = document.getElementById(assistantMsgId);
    if (bubble) {
      bubble.classList.remove("thinking");
      bubble.innerHTML = `
        <strong>Assistant</strong>
        <p class="chat-error">${escapeHtml(error.message || "Metadata layer upload failed.")}</p>
      `;
    }
  } finally {
    if (metadataLayerButton) {
      metadataLayerButton.disabled = false;
      metadataLayerButton.textContent = "Add Metadata Layer";
    }
    assistantThread.scrollTop = assistantThread.scrollHeight;
  }
}

// Chatbot RAG submission to backend Flask
assistantForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = assistantInput.value.trim();
  if (!question) {
    return;
  }

  // Clear empty state and append user message
  const emptyState = assistantThread.querySelector(".assistant-empty");
  if (emptyState) {
    emptyState.remove();
  }

  const userMsgId = `user-msg-${Date.now()}`;
  const assistantMsgId = `assistant-msg-${Date.now()}`;
  const requestActiveFile = activeWorkflowDataset || activeFilename || "";
  const submitButton = assistantForm.querySelector("button[type='submit']");

  assistantThread.insertAdjacentHTML("beforeend", `
    <div class="assistant-message user-chat-message" id="${userMsgId}">
      <strong>You</strong>
      <p>${escapeHtml(question)}</p>
    </div>
  `);
  
  assistantInput.value = "";
  assistantInput.disabled = true;
  if (submitButton) submitButton.disabled = true;
  assistantThread.scrollTop = assistantThread.scrollHeight;

  // Append interactive thinking indicator
  assistantThread.insertAdjacentHTML("beforeend", `
    <div class="assistant-message assistant-chat-message thinking" id="${assistantMsgId}">
      <strong>✨ Assistant</strong>
      <div class="chat-thinking-indicator">
        <div class="thinking-dots"><span></span><span></span><span></span></div>
        <span class="thinking-label">AI is analyzing your file and formulating an answer...</span>
      </div>
    </div>
  `);
  try {
    const activeFiles = (uploadedSources || [])
      .filter((s) => s.querySelected !== false)
      .map((s) => s.backendName || s.name || s.filename)
      .filter(Boolean);
    if (!activeFiles.length && uploadedSources.length) throw new Error("Select at least one source for this question.");
    if (!activeFiles.length && (activeWorkflowDataset || activeFilename)) {
      activeFiles.push(activeWorkflowDataset || activeFilename);
    }

    const response = await fetch(apiUrl("/api/query/stream"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        question: question,
        session_id: ragSessionId,
        active_file: requestActiveFile,
        uploaded_files: Array.from(new Set(activeFiles)),
      })
    });

    const thinkingBubble = document.getElementById(assistantMsgId);
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.message || payload.error || `Chat request failed (${response.status})`);
    }

    const data = await readRagStream(response, thinkingBubble);
    if (thinkingBubble) {
      thinkingBubble.classList.remove("thinking");
      thinkingBubble.innerHTML = `
        <strong>✨ Assistant</strong>
        <div class="chat-route">Route: ${escapeHtml(data.route.replace("_", " "))}</div>
        ${renderAgentWorkflowSteps(data.steps)}
        <div class="chat-reply-content">${formatMarkdown(data.reply)}</div>
        ${renderAnalyticsDetails(data.analytics)}
        ${renderSourceCards(data.sources)}
        ${renderProvenance(data.provenance)}
        ${renderFeedbackActions(assistantMsgId, question, data.reply, data.route, requestActiveFile)}
      `;
    }
  } catch (error) {
    const thinkingBubble = document.getElementById(assistantMsgId);
    if (thinkingBubble) {
      thinkingBubble.classList.remove("thinking");
      thinkingBubble.innerHTML = `
        <strong>✨ Assistant</strong>
        <p class="chat-error">${escapeHtml(error.message || "The AI assistant request failed.")}</p>
      `;
    }
  } finally {
    assistantInput.disabled = false;
    if (submitButton) submitButton.disabled = false;
    assistantInput.focus();
    assistantThread.scrollTop = assistantThread.scrollHeight;
  }
});

async function readRagStream(response, thinkingBubble) {
  if (!response.body) {
    throw new Error("Streaming responses are not supported in this browser.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";
  let reply = "";
  let sources = [];
  let route = "knowledge_base";
  let analytics = null;
  let provenance = null;
  let hasStartedStreaming = false;
  let steps = [];

  while (true) {
    const { value, done } = await reader.read();
    pending += decoder.decode(value || new Uint8Array(), { stream: !done });
    const eventBlocks = pending.split("\n\n");
    pending = eventBlocks.pop() || "";

    for (const eventBlock of eventBlocks) {
      const dataLine = eventBlock.split("\n").find((line) => line.startsWith("data: "));
      if (!dataLine) continue;
      const eventData = JSON.parse(dataLine.slice(6));
      route = eventData.route || route;
      if (eventData.type === "sources") {
        sources = eventData.sources || [];
      } else if (eventData.type === "provenance") {
        provenance = eventData.provenance || null;
      } else if (eventData.type === "step") {
        steps.push(eventData);
        if (thinkingBubble && !hasStartedStreaming) {
          const icon = eventData.status === "completed" ? "✓" : eventData.status === "error" ? "⚠" : "⚡";
          thinkingBubble.innerHTML = `
            <strong>✨ Assistant</strong>
            <div class="agent-workflow-tracker">
              <span class="step-pill ${escapeHtml(eventData.status || "running")}">${icon} ${escapeHtml(eventData.label || eventData.step)}</span>
            </div>
          `;
        }
      } else if (eventData.type === "analytics") {
        analytics = eventData.analytics || null;
      } else if (eventData.type === "token") {
        reply += eventData.token || "";
        if (eventData.sources) sources = eventData.sources;
        if (!hasStartedStreaming && reply.trim()) {
          hasStartedStreaming = true;
          if (thinkingBubble) {
            thinkingBubble.classList.remove("thinking");
            thinkingBubble.innerHTML = `
              <strong>✨ Assistant</strong>
              <div class="chat-route">Route: ${escapeHtml(route.replace("_", " "))}</div>
              <div class="chat-reply-content"></div>
            `;
          }
        }
      } else if (eventData.type === "error") {
        throw new Error(eventData.message || "RAG query failed");
      }
    }

    if (thinkingBubble && hasStartedStreaming) {
      const routeEl = thinkingBubble.querySelector(".chat-route");
      if (routeEl) routeEl.textContent = `Route: ${route.replace("_", " ")}`;
      const replyEl = thinkingBubble.querySelector(".chat-reply-content");
      if (replyEl) replyEl.innerHTML = formatMarkdown(reply);
    }
    assistantThread.scrollTop = assistantThread.scrollHeight;
    if (done) break;
  }
  return { reply, sources, route, analytics, steps, provenance };
}

const chatFeedbackContext = new Map();
function renderFeedbackActions(msgId, question = "", reply = "", route = "", activeFile = "") {
  chatFeedbackContext.set(msgId, {question, reply, route, active_file: activeFile, session_id: ragSessionId});
  return `
    <div class="chat-feedback-container" id="feedback-container-${msgId}" data-msg-id="${msgId}">
      <span class="feedback-prompt">Was this helpful?</span>
      <div class="feedback-buttons">
        <button type="button" class="feedback-btn like-btn" title="Good response" onclick="handleChatFeedback('${msgId}', 'like')">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3zM7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"></path></svg>
          <span>Helpful</span>
        </button>
        <button type="button" class="feedback-btn dislike-btn" title="Not helpful" onclick="handleChatFeedback('${msgId}', 'dislike')">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H5.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3zm7-13h2.67A2.31 2.31 0 0 1 22 4v7a2.31 2.31 0 0 1-2.33 2H17"></path></svg>
          <span>Not helpful</span>
        </button>
      </div>
      <span class="feedback-status" id="feedback-status-${msgId}"></span>
    </div>
  `;
}

window.handleChatFeedback = async function(msgId, rating) {
  const container = document.getElementById(`feedback-container-${msgId}`);
  const statusEl = document.getElementById(`feedback-status-${msgId}`);
  if (!container) return;

  const likeBtn = container.querySelector(".like-btn");
  const dislikeBtn = container.querySelector(".dislike-btn");

  if (likeBtn) likeBtn.classList.remove("active");
  if (dislikeBtn) dislikeBtn.classList.remove("active");

  if (rating === "like" && likeBtn) likeBtn.classList.add("active");
  if (rating === "dislike" && dislikeBtn) dislikeBtn.classList.add("active");

  if (likeBtn) likeBtn.disabled = true;
  if (dislikeBtn) dislikeBtn.disabled = true;
  if (statusEl) statusEl.textContent = "Saving...";

  try {
    const bubble = document.getElementById(msgId);
    const replyText = bubble ? (bubble.querySelector(".chat-reply-content")?.innerText || "") : "";
    const routeText = bubble ? (bubble.querySelector(".chat-route")?.innerText || "") : "";

    const response = await fetch(apiUrl("/api/feedback"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...(chatFeedbackContext.get(msgId) || {}),
        message_id: msgId,
        rating: rating,
        reply: replyText.slice(0, 500),
        route: routeText.replace("Route: ", "").trim(),
        active_file: chatFeedbackContext.get(msgId)?.active_file || ""
      })
    });
    if (response.ok) {
      if (statusEl) {
        statusEl.textContent = rating === "like" ? "Thanks for your feedback!" : "Feedback recorded!";
        statusEl.className = "feedback-status saved";
      }
    } else {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.message || `Feedback could not be saved (${response.status}). Please try again.`);
    }
  } catch (err) {
    if (likeBtn) likeBtn.classList.remove("active");
    if (dislikeBtn) dislikeBtn.classList.remove("active");
    if (likeBtn) likeBtn.disabled = false;
    if (dislikeBtn) dislikeBtn.disabled = false;
    if (statusEl) {
      statusEl.textContent = err.message || "Feedback could not be saved. Please try again.";
      statusEl.className = "feedback-status error";
    }
  }
};

function renderSourceCards(sources) {
  if (!sources?.length) return "";
  return `<details class="answer-sources"><summary>Sources used (${sources.length})</summary>${sources.map((source) =>
    `<div><strong>${escapeHtml(source.citation || "Source")}</strong> ${escapeHtml(source.filename || "")}
    ${source.page_number ? ` · page ${escapeHtml(String(source.page_number))}` : ""}
    ${source.record_path ? ` · record ${escapeHtml(source.record_path)}` : ""}
    ${source.row_start ? ` · row ${escapeHtml(String(source.row_start))}` : ""}
    ${source.source_type ? ` · ${escapeHtml(source.source_type.replaceAll("_", " "))}` : ""}</div>`).join("")}</details>`;
}

function renderAnalyticsDetails(analytics) {
  if (!analytics) return "";
  const confidence = Number(analytics.confidence);
  const confidenceText = Number.isFinite(confidence) ? `${Math.round(confidence * 100)}%` : "Unknown";
  const sql = analytics.sql
    ? `<pre class="analytics-sql"><code>${escapeHtml(analytics.sql)}</code></pre>`
    : `<p class="analytics-muted">No SQL was executed.</p>`;
  return `
    <details class="analytics-details">
      <summary>Analytics Details</summary>
      <div class="analytics-meta">
        <span><strong>Engine:</strong> ${escapeHtml(analytics.engine || "duckdb")}</span>
        <span><strong>Confidence:</strong> ${escapeHtml(confidenceText)}</span>
      </div>
      <p>${escapeHtml(analytics.explanation || "")}</p>
      ${sql}
      ${renderAnalyticsChart(analytics)}
      ${renderAnalyticsTable(analytics)}
    </details>
  `;
}

function renderAnalyticsTable(analytics) {
  const columns = analytics.columns || [];
  const rows = analytics.rows || [];
  if (!columns.length || !rows.length) return "";
  return `
    <div class="analytics-table-wrap">
      <table class="analytics-table">
        <thead><tr>${columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows.map((row) => `
            <tr>${columns.map((_, index) => `<td>${escapeHtml(row[index] ?? "")}</td>`).join("")}</tr>
          `).join("")}
        </tbody>
      </table>
      ${analytics.truncated ? `<p class="analytics-muted">Results were truncated for display.</p>` : ""}
    </div>
  `;
}

function renderAnalyticsChart(analytics) {
  const visualization = analytics.visualization || {};
  const columns = analytics.columns || [];
  const rows = analytics.rows || [];
  if (!rows.length || columns.length < 2 || visualization.type === "table") return "";
  const xIndex = Math.max(0, columns.indexOf(visualization.x || columns[0]));
  const yIndex = Math.max(0, columns.indexOf(visualization.y || columns[1]));
  const points = rows.slice(0, 20).map((row) => ({
    label: String(row[xIndex] ?? ""),
    value: Number(row[yIndex])
  })).filter((point) => Number.isFinite(point.value));
  if (!points.length) return "";
  if (visualization.type === "line") {
    return renderLineChart(points, visualization.title || "Analytics Chart");
  }
  return renderBarChart(points, visualization.title || "Analytics Chart");
}

function renderBarChart(points, title) {
  const max = Math.max(...points.map((point) => point.value), 1);
  return `
    <div class="analytics-chart" aria-label="${escapeAttribute(title)}">
      <strong>${escapeHtml(title)}</strong>
      ${points.map((point) => `
        <div class="analytics-bar-row">
          <span>${escapeHtml(point.label)}</span>
          <div><i style="width:${Math.max(2, (point.value / max) * 100)}%"></i></div>
          <b>${escapeHtml(point.value)}</b>
        </div>
      `).join("")}
    </div>
  `;
}

function renderLineChart(points, title) {
  const max = Math.max(...points.map((point) => point.value), 1);
  const width = 520;
  const height = 160;
  const coords = points.map((point, index) => {
    const x = points.length === 1 ? width / 2 : (index / (points.length - 1)) * width;
    const y = height - (point.value / max) * (height - 20) - 10;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  return `
    <div class="analytics-chart">
      <strong>${escapeHtml(title)}</strong>
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeAttribute(title)}">
        <polyline fill="none" stroke="currentColor" stroke-width="3" points="${coords}"></polyline>
      </svg>
    </div>
  `;
}

workflowButtons.forEach((button) => {
  button.addEventListener("click", () => {
    renderWorkflowActions(button.dataset.workflow);
  });
});

centerViewButtons.forEach((button) => {
  button.addEventListener("click", () => {
    setCenterView(button.dataset.centerView);
  });
});

panelControlButtons.forEach((button) => {
  button.addEventListener("click", () => {
    updatePanelLayout(button.dataset.panelControl, button.dataset.panelTarget);
  });
});

restorePanelButtons.forEach((button) => {
  button.addEventListener("click", () => {
    restorePanel(button.dataset.restorePanel);
  });
});

resizeHandles.forEach((handle) => {
  handle.addEventListener("pointerdown", startPanelResize);
});

window.addEventListener("pointermove", resizePanels);
window.addEventListener("pointerup", stopPanelResize);

connectStreamButton.addEventListener("click", connectStream);
disconnectStreamButton.addEventListener("click", disconnectStream);
sourceList.addEventListener("change", (event) => {
  if (event.target.matches(".query-source-toggle")) {
    const item = event.target.closest("[data-source-id]");
    const source = uploadedSources.find((entry) => entry.id === item?.dataset.sourceId);
    if (source) source.querySelected = event.target.checked;
  }
});
sourceList.addEventListener("click", (event) => {
  if (event.target.closest(".query-source-label")) return;
  const item = event.target.closest("[data-source-id]");
  if (!item) {
    return;
  }
  const source = uploadedSources.find((entry) => entry.id === item.dataset.sourceId);
  if (!source) {
    return;
  }
  activateSource(source);
});

function setCenterView(viewName) {
  const validViews = ["chat", "activity", "visualization"];
  const nextView = validViews.includes(viewName) ? viewName : "chat";
  centerViewPanels.forEach((panel) => {
    panel.classList.toggle("is-active", panel.dataset.viewPanel === nextView);
  });
  centerViewButtons.forEach((button) => {
    button.classList.toggle("is-active", button.dataset.centerView === nextView);
  });
  if (centerTitle) {
    const titles = {
      chat: "Assistant",
      activity: "Activity",
      visualization: "Visualization",
    };
    centerTitle.textContent = titles[nextView];
  }
  if (nextView === "visualization") {
    redrawActiveChart();
  }
}

function updatePanelLayout(action, panelName) {
  if (!["sources", "center", "studio"].includes(panelName)) {
    return;
  }

  if (action === "collapse") {
    workspace.classList.toggle(`collapsed-${panelName}`);
    redrawActiveChart();
  }
}

function restorePanel(panelName) {
  workspace.classList.remove(`collapsed-${panelName}`);
  redrawActiveChart();
}

function getColumnWidth(variableName, fallback) {
  const value = getComputedStyle(workspace).getPropertyValue(variableName).trim();
  const parsed = Number.parseInt(value, 10);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function startPanelResize(event) {
  const handle = event.currentTarget;
  activeResizeHandle = handle.dataset.resizeHandle;
  resizeStartX = event.clientX;
  resizeStartColumns = {
    sources: getColumnWidth("--sources-column", 300),
    studio: getColumnWidth("--studio-column", 300),
  };
  document.body.classList.add("is-resizing-panels");
  handle.setPointerCapture?.(event.pointerId);
}

function resizePanels(event) {
  if (!activeResizeHandle) {
    return;
  }
  const delta = event.clientX - resizeStartX;
  if (activeResizeHandle === "left" && !workspace.classList.contains("collapsed-sources")) {
    const nextWidth = clamp(resizeStartColumns.sources + delta, 220, 460);
    workspace.style.setProperty("--sources-column", `${nextWidth}px`);
  }
  if (activeResizeHandle === "right" && !workspace.classList.contains("collapsed-studio")) {
    const nextWidth = clamp(resizeStartColumns.studio - delta, 220, 460);
    workspace.style.setProperty("--studio-column", `${nextWidth}px`);
  }
  redrawActiveChart();
}

function stopPanelResize() {
  if (!activeResizeHandle) {
    return;
  }
  activeResizeHandle = null;
  document.body.classList.remove("is-resizing-panels");
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function setActiveWorkflowDataset(filename, label = "active dataset") {
  if (!filename) {
    return;
  }
  activeWorkflowDataset = filename;
  activeWorkflowLabel = label;
  if (activeTarget) {
    const displayLabel = label === "live stream capture" ? "Live stream capture" : label;
    activeTarget.textContent = displayLabel;
    activeTarget.title = `Active workflow target: ${displayLabel} (${filename})`;
  }
  refreshAiHealth();
}

// Upload a file to the Flask server background
async function syncFileToBackend(file) {
  const formData = new FormData();
  formData.append("file", file);

  try {
    const response = await fetch(apiUrl("/api/upload"), {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      console.error("Failed to sync file to backend:", file.name);
      const source = uploadedSources.find((item) => item.name === file.name);
      if (source) {
        source.indexStatus = "failed";
      }
      renderSources();
    } else {
      const result = await response.json();
      console.log("Successfully synced file to backend pipeline:", result.filename || file.name);
      const source = uploadedSources.find((item) => item.name === file.name);
      if (source && result.filename) {
        source.backendName = result.filename;
        source.indexStatus = "queued";
      }
      if ((activeFilename === file.name || activeWorkflowDataset === file.name) && result.filename) {
        activeFilename = result.filename;
        setActiveWorkflowDataset(result.filename, file.name);
      }
      renderSources();
      return result;
    }
  } catch (error) {
    console.error("Error syncing file to backend:", error);
    const source = uploadedSources.find((item) => item.name === file.name);
    if (source) {
      source.indexStatus = "failed";
    }
    renderSources();
  }
  return null;
}

function extractKeysFromJson(data) {
  const keys = new Set();
  function traverse(obj, prefix = "") {
    if (!obj || typeof obj !== "object") return;
    if (Array.isArray(obj)) {
      obj.slice(0, 10).forEach((item) => traverse(item, prefix));
      return;
    }
    for (const [k, v] of Object.entries(obj)) {
      keys.add(prefix ? `${prefix}.${k}` : k);
      keys.add(k);
      if (v && typeof v === "object" && !Array.isArray(v)) {
        traverse(v, prefix ? `${prefix}.${k}` : k);
      }
    }
  }
  traverse(data);
  return Array.from(keys);
}

function detectCandidatePrimaryKey(headers, isMongo = false) {
  if (!headers || !headers.length) return "";
  if (isMongo) {
    return headers.find((h) => h === "_id" || h.toLowerCase().endsWith("id") || h.toLowerCase().endsWith("number")) || "_id";
  }
  return headers.find((h) => {
    const norm = h.toLowerCase().replace(/[^a-z0-9]/g, "");
    return norm === "id" || norm.endsWith("id") || norm.endsWith("number") || norm.endsWith("pk") || norm.endsWith("key") || norm.endsWith("code");
  }) || headers[0];
}

function updatePrimaryKeySelectOptions(headers, isDatasetSwitch = false) {
  const pkContainer = document.getElementById("primaryKeyCheckboxList");
  const pkSelect = document.getElementById("primaryKeySelect");
  const dbSelect = document.getElementById("dbEngineSelect");
  const isMongo = dbSelect && dbSelect.value === "MongoDB";
  const validHeaders = Array.isArray(headers) ? headers : [];

  if (pkContainer) {
    if (validHeaders.length === 0) {
      pkContainer.innerHTML = isMongo
        ? `<label class="db-pk-checkbox-item"><input type="checkbox" name="primaryKeyCheckbox" value="_id" checked disabled> <span class="db-pk-checkbox-label">_id (MongoDB default)</span></label>`
        : `<div class="db-pk-empty-text">(No columns detected)</div>`;
      return;
    }

    const currentChecked = new Set();
    if (!isDatasetSwitch) {
      pkContainer.querySelectorAll("input[name='primaryKeyCheckbox']:checked").forEach((cb) => {
        if (validHeaders.includes(cb.value)) {
          currentChecked.add(cb.value);
        }
      });
    }

    const candidatePk = detectCandidatePrimaryKey(validHeaders, isMongo);

    let itemsHtml = "";
    if (isMongo) {
      itemsHtml += `<label class="db-pk-checkbox-item"><input type="checkbox" name="primaryKeyCheckbox" value="_id" checked disabled> <span class="db-pk-checkbox-label">_id (MongoDB default)</span></label>`;
    }

    validHeaders.filter((h) => h !== "_id").forEach((h) => {
      const isChecked = currentChecked.has(h) || (!currentChecked.size && !isMongo && h === candidatePk);
      itemsHtml += `
        <label class="db-pk-checkbox-item">
          <input type="checkbox" name="primaryKeyCheckbox" value="${escapeAttribute(h)}"${isChecked ? " checked" : ""}>
          <span class="db-pk-checkbox-label">${escapeHtml(h)}</span>
        </label>
      `;
    });

    pkContainer.innerHTML = itemsHtml;
    return;
  }

  if (pkSelect) {
    if (validHeaders.length === 0) {
      pkSelect.innerHTML = isMongo
        ? `<option value="_id" selected>_id (MongoDB default)</option>`
        : `<option value="">(No columns detected)</option>`;
      return;
    }

    const selectedValues = new Set();
    if (!isDatasetSwitch) {
      Array.from(pkSelect.selectedOptions || []).map((opt) => opt.value).forEach((val) => {
        if (validHeaders.includes(val)) {
          selectedValues.add(val);
        }
      });
    }

    const candidatePk = detectCandidatePrimaryKey(validHeaders, isMongo);

    let optionsHtml = isMongo ? `<option value="_id"${selectedValues.has("_id") || (!selectedValues.size && candidatePk === "_id") ? " selected" : ""}>_id (MongoDB default)</option>` : "";
    optionsHtml += validHeaders.filter((h) => h !== "_id").map((h) => {
      const isSel = selectedValues.has(h) || (!selectedValues.size && h === candidatePk) ? " selected" : "";
      return `<option value="${escapeAttribute(h)}"${isSel}>${escapeHtml(h)}</option>`;
    }).join("");

    pkSelect.innerHTML = optionsHtml;
  }
}

function loadFiles(files) {
  if (!files.length) {
    return;
  }

  files.forEach((file) => {
    const source = addSource(file);
    const uploadPromise = syncFileToBackend(file);
    source.uploadPromise = uploadPromise;
    uploadSyncPromises.push(uploadPromise); // Sync in the background to Flask
  });
  renderSources();

  const latestCsv = [...files].reverse().find((file) => getFileType(file) === "csv");
  if (latestCsv) {
    loadCsvFile(latestCsv);
    return;
  }

  const latestFile = files[files.length - 1];
  if (latestFile) {
    const source = uploadedSources.find((s) => s.name === latestFile.name);
    if (source) {
      activateSource(source);
    }
  }

  const total = uploadedSources.length;
  fileMeta.textContent = `${total.toLocaleString()} source${total === 1 ? "" : "s"} added.`;
}

function addSource(file) {
  const source = {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
    name: file.name,
    backendName: file.name,
    file,
    size: file.size,
    type: getFileType(file),
    indexStatus: "uploading",
  };
  uploadedSources.push(source);
  return source;
}

function renderSources() {
  if (!uploadedSources.length) {
    sourceList.innerHTML = '<div class="empty-source">Uploaded files will appear here.</div>';
    return;
  }

  sourceList.innerHTML = uploadedSources
    .map(
      (source) => `
        <article class="source-item${(source.backendName || source.name) === activeWorkflowDataset ? " is-active" : ""}" data-source-id="${escapeHtml(source.id)}">
          <label class="query-source-label"><input class="query-source-toggle" type="checkbox" aria-label="Use ${escapeAttribute(source.name)} in chat" ${source.querySelected !== false ? "checked" : ""}> Use in chat</label>
          <span class="source-badge">${escapeHtml(source.type)}</span>
          <strong>${escapeHtml(source.name)}</strong>
          <span>${formatBytes(source.size)}</span>
          <span class="source-index-status is-${escapeAttribute(source.indexStatus || "pending")}">${escapeHtml(source.indexStatus || "pending")}</span>
          ${(source.backendName || source.name) === activeWorkflowDataset ? "<em>Active target</em>" : ""}
        </article>
      `,
    )
    .join("");
}

async function activateSource(source) {
  let filename = source.backendName || source.name;
  setActiveWorkflowDataset(filename, source.name);
  renderSources();

  if (!["csv", "excel"].includes(source.type)) {
    activeFilename = filename;
    resetDashboard("Visualization supports CSV and Excel files.");
    fileMeta.innerHTML = `<span>${escapeHtml(source.name)} is selected for RAG and Studio workflows. Visualization supports CSV and Excel files.</span>`;

    if (source.type === "json" && source.file) {
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result || ""));
          const keys = extractKeysFromJson(parsed);
          if (keys && keys.length > 0) {
            activeDataset = { headers: keys, rows: [], profiles: [], missingTotal: 0 };
            updatePrimaryKeySelectOptions(keys, true);
          }
        } catch {
          // ignore
        }
      };
      reader.readAsText(source.file);
    } else {
      updatePrimaryKeySelectOptions(activeDataset.headers || [], true);
    }
    return;
  }

  fileMeta.innerHTML = `<span>Loading ${escapeHtml(source.name)} into the visualization workspace...</span>`;

  if (source.type === "csv" && source.file) {
    loadCsvFile(source.file, { backendName: filename, label: source.name });
    return;
  }

  try {
    if (source.uploadPromise) {
      await source.uploadPromise;
    }
    filename = source.backendName || source.name;
    await loadDatasetProfileFromBackend(filename, source.name);
  } catch (error) {
    fileMeta.innerHTML = `<span>Could not load ${escapeHtml(source.name)} for visualization: ${escapeHtml(error.message)}</span>`;
  }
}

async function loadDatasetProfileFromBackend(filename, label = filename) {
  const response = await fetch(apiUrl(`/api/dataset-profile?filename=${encodeURIComponent(filename)}`));
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.message || `Profile request failed (${response.status})`);
  }
  activeFilename = payload.filename || filename;
  setActiveWorkflowDataset(payload.filename || filename, label);
  activeDataset = profileDataset(payload.headers || [], payload.rows || []);
  const rowText = payload.truncated
    ? `${Number(payload.sampled_rows || 0).toLocaleString()} sampled of ${Number(payload.row_count || 0).toLocaleString()} rows`
    : `${Number(payload.row_count || 0).toLocaleString()} rows`;
  fileMeta.innerHTML = `<span>${escapeHtml(label)} loaded into the data workspace (${rowText}).</span>`;
  renderDashboard();
  loadCandidateTargets(activeFilename);
}

function getFileType(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".csv")) return "csv";
  if (name.endsWith(".pdf")) return "pdf";
  if (name.endsWith(".xlsx") || name.endsWith(".xls")) return "excel";
  if (name.endsWith(".json") || name.endsWith(".jsonl")) return "json";
  if (name.endsWith(".txt") || name.endsWith(".md")) return "text";
  return "file";
}

function loadCsvFile(file, options = {}) {
  const reader = new FileReader();
  reader.onload = () => {
    const parsed = parseCsv(String(reader.result || ""));
    if (!parsed.headers.length) {
      fileMeta.innerHTML = "<span>The selected CSV file does not contain readable data.</span>";
      resetDashboard();
      return;
    }

    activeFilename = options.backendName || file.name; // Keep track of current active file in workspace
    setActiveWorkflowDataset(options.backendName || file.name, options.label || file.name);
    activeDataset = profileDataset(parsed.headers, parsed.rows);
    fileMeta.innerHTML = `<span>${escapeHtml(options.label || file.name)} loaded into the data workspace.</span>`;
    renderDashboard();
    loadCandidateTargets(activeFilename);
  };
  reader.readAsText(file);
}

function renderWorkflowActions(workflowKey) {
  const workflow = workflowActions[workflowKey];
  if (!workflow) {
    return;
  }
  setCenterView("activity");

  const card = document.querySelector(`[data-workflow-card="${workflowKey}"]`);
  const subActionPanel = document.querySelector(`[data-sub-actions="${workflowKey}"]`);
  if (!card || !subActionPanel) {
    return;
  }

  const shouldOpen = !card.classList.contains("is-open");

  document.querySelectorAll(".workflow-card").forEach((item) => item.classList.remove("is-open"));
  workflowButtons.forEach((button) => {
    button.classList.remove("is-active");
  });

  if (!shouldOpen) {
    workflowOutput.innerHTML = "<span>Choose a Studio action on the right. Detailed workflow results and download links will appear here.</span>";
    updateStudioResult({
      title: "Ready",
      message: "Select an action to see a short status here.",
    });
    return;
  }

  card.classList.add("is-open");
  document.querySelector(`[data-workflow="${workflowKey}"]`).classList.add("is-active");

  if (workflowKey === "storage") {
    let candidatePk = "";
    if (activeDataset && activeDataset.headers && activeDataset.headers.length > 0) {
      candidatePk = detectCandidatePrimaryKey(activeDataset.headers);
    }

    let pkCheckboxesHtml = "";
    if (activeDataset && activeDataset.headers && activeDataset.headers.length > 0) {
      pkCheckboxesHtml = activeDataset.headers.map((h) => {
        const isSel = (h === candidatePk) ? " checked" : "";
        return `
          <label class="db-pk-checkbox-item">
            <input type="checkbox" name="primaryKeyCheckbox" value="${escapeAttribute(h)}"${isSel}>
            <span class="db-pk-checkbox-label">${escapeHtml(h)}</span>
          </label>
        `;
      }).join("");
    } else {
      pkCheckboxesHtml = `<div class="db-pk-empty-text">(No columns detected)</div>`;
    }

    const hdfsAction = workflow.actions.find((a) => a.action === "hdfs_uploading") || { label: "HDFS Uploading", action: "hdfs_uploading" };
    const otherActions = workflow.actions.filter((a) => a.action !== "hdfs_uploading");

    subActionPanel.innerHTML = `
      <button class="sub-action-button" type="button" data-workflow-key="storage" data-action-key="${escapeAttribute(hdfsAction.action)}">
        ${escapeHtml(hdfsAction.label)}
      </button>
      <div class="db-engine-select-container">
        <label for="dbEngineSelect">Target Database:</label>
        <select id="dbEngineSelect" class="db-engine-select">
          <option value="PostgreSQL">PostgreSQL</option>
          <option value="MongoDB">MongoDB</option>
          <option value="DuckDB">DuckDB</option>
        </select>
      </div>
      <div class="db-engine-select-container" style="margin-top: 6px;">
        <label>Primary Key Column(s):</label>
        <div id="primaryKeyCheckboxList" class="db-pk-checkbox-container">
          ${pkCheckboxesHtml}
        </div>
        <span class="db-hint" style="font-size: 0.72rem; color: var(--muted); margin-top: 2px;">Check 1 or more columns for composite PK</span>
      </div>
      ${otherActions.map((item) => `
        <button class="sub-action-button" type="button" data-workflow-key="storage" data-action-key="${escapeAttribute(item.action)}">
          ${escapeHtml(item.label)}
        </button>
      `).join("")}
    `;
  } else {
    subActionPanel.innerHTML = workflow.actions
      .map(
        (item) => `
          <button class="sub-action-button" type="button" data-workflow-key="${escapeAttribute(workflowKey)}" data-action-key="${escapeAttribute(item.action)}">
            ${escapeHtml(item.label)}
          </button>
        `,
      )
      .join("");
  }

  const dbSelect = subActionPanel.querySelector("#dbEngineSelect");
  if (dbSelect) {
    dbSelect.addEventListener("change", () => {
      updatePrimaryKeySelectOptions(activeDataset.headers || []);
    });
  }

  subActionPanel.querySelectorAll("[data-action-key]").forEach((button) => {
    button.addEventListener("click", () => {
      runWorkflowAction(button.dataset.workflowKey, button.dataset.actionKey);
    });
  });

  const overview = getWorkflowOverview(workflowKey);
  workflowOutput.innerHTML = `<strong>${escapeHtml(workflow.label)}</strong><span>${overview}</span>`;
  updateStudioResult({
    title: workflow.label,
    message: overview,
  });
}

function getWorkflowOverview(workflowKey) {
  if (workflowKey === "reckoning") {
    return "Cleans the active CSV in one pass: fills missing values, standardizes inconsistent text, adds schema-friendly fields, then creates a downloadable cleaned file.";
  }
  if (workflowKey === "storage") {
    return "Simulates HDFS upload commands, designs a table, stores CSV rows in SQLite, exports a storage snapshot, and runs simple database queries.";
  }
  if (workflowKey === "distributed") {
    return "Demo module listed for distributed processing and data pipeline concepts.";
  }
  if (workflowKey === "prediction") {
    return "Trains ML models (Classifier/Regressor) on active data, runs AI RAG questions, and outputs predictions.";
  }
  if (workflowKey === "aiApplications") {
    return "Demo module listed for applied AI application patterns.";
  }
  if (workflowKey === "vectordb") {
    return "Manages high-dimensional vector embeddings, pgvector / ChromaDB storage backends, semantic chunking, and live similarity query testing.";
  }
  return "Select an action to call the backend workflow.";
}

async function runWorkflowAction(workflowKey, actionKey) {
  const workflow = workflowActions[workflowKey];
  const action = workflow?.actions.find((item) => item.action === actionKey);
  if (!workflow || !action) {
    return;
  }

  if (workflowKey === "prediction" && actionKey === "rag") {
    setCenterView("chat");
    updateStudioResult({
      title: "RAG AI Assistant",
      message: "Indexing available pipeline documents. Ask a grounded question in the Assistant panel.",
    });
    fetch(apiUrl("/api/index-documents"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: false }),
    }).then(refreshIndexStatus).catch(() => {});
    assistantInput.focus();
    return;
  }

  setCenterView("activity");
  if (action.isPlaceholder) {
    const message = "This module is listed for the demo and can be implemented later.";
    workflowOutput.innerHTML = `
      <strong>${escapeHtml(action.label)}</strong>
      <div class="workflow-notification">${escapeHtml(message)}</div>
    `;
    updateStudioResult({
      title: action.label,
      message,
    });
    return;
  }

  workflowOutput.innerHTML = `<strong>${escapeHtml(action.label)}</strong><span>Sending request to Flask backend for ${escapeHtml(activeWorkflowLabel)}.</span>`;
  updateStudioResult({
    title: action.label,
    message: `Running on ${activeWorkflowLabel}...`,
  });

  try {
    if (uploadSyncPromises.length) {
      workflowOutput.innerHTML = `<strong>${escapeHtml(action.label)}</strong><span>Finishing file upload sync before running the workflow...</span>`;
      updateStudioResult({
        title: action.label,
        message: "Finishing file upload sync...",
      });
      await Promise.allSettled(uploadSyncPromises);
      uploadSyncPromises = [];
    }

    let dbEngine = "PostgreSQL";
    let primaryKeyChoice = [];
    if (workflowKey === "storage") {
      const dbSelect = document.getElementById("dbEngineSelect");
      if (dbSelect) {
        dbEngine = dbSelect.value;
      }
      const pkCheckboxes = document.querySelectorAll("#primaryKeyCheckboxList input[name='primaryKeyCheckbox']:checked");
      if (pkCheckboxes && pkCheckboxes.length > 0) {
        primaryKeyChoice = Array.from(pkCheckboxes).map((cb) => cb.value.trim()).filter(Boolean);
      } else {
        const pkSelect = document.getElementById("primaryKeySelect") || document.getElementById("primaryKeyInput");
        if (pkSelect) {
          if (pkSelect.selectedOptions && pkSelect.selectedOptions.length > 0) {
            primaryKeyChoice = Array.from(pkSelect.selectedOptions).map((opt) => opt.value.trim()).filter(Boolean);
          } else if (pkSelect.value) {
            primaryKeyChoice = [pkSelect.value.trim()];
          }
        }
      }
    }

    if (workflowKey === "vectordb") {
      if (actionKey === "vectordb_status") {
        await handleVectorDbStatusAction();
        return;
      }
      if (actionKey === "vectordb_search_test") {
        renderVectorDbSearchTester();
        return;
      }
      if (actionKey === "vectordb_reindex") {
        await handleVectorDbReindexAction();
        return;
      }
      if (actionKey === "vectordb_purge") {
        await handleVectorDbPurgeAction();
        return;
      }
    }

    if (workflowKey === "storage" && actionKey === "query") {
      renderInteractiveQueryEditor(dbEngine);
      return;
    }

    const response = await fetch(apiUrl("/api/workflow"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        workflow: workflowKey,
        action: actionKey,
        dataset: activeWorkflowDataset || activeFilename,
        db_type: dbEngine,
        primary_key: primaryKeyChoice,
      }),
    });

    if (!response.ok) {
      let errorPayload = null;
      try {
        errorPayload = await response.json();
      } catch {
        errorPayload = { title: "Workflow Error", message: await response.text() };
      }
      workflowOutput.innerHTML = renderWorkflowResult({
        title: errorPayload.title || action.label,
        message: errorPayload.message || `Backend request failed with status ${response.status}`,
        status: "error",
      });
      updateStudioResult({
        title: errorPayload.title || action.label,
        message: errorPayload.message || `Backend request failed with status ${response.status}`,
        status: "error",
      });
      return;
    }

    const result = await response.json();
    workflowOutput.innerHTML = renderWorkflowResult(result);
    updateStudioResult(result);
    
    // Add Prediction Form if schema is returned
    if (result.schema) {
      const formContainer = document.getElementById("prediction-form-container");
      if (formContainer) {
        let schemaFields = [];
        try {
          schemaFields = JSON.parse(result.schema);
        } catch (e) {
          console.error("Failed to parse schema", e);
        }
        
        if (schemaFields.length > 0) {
          let formHtml = `<form id="sparkPredictionForm" class="prediction-form">
            <h4>Make a Prediction</h4>
            <div class="prediction-inputs">`;
          
          schemaFields.forEach(field => {
            formHtml += `
              <div class="form-group">
                <label>${escapeHtml(field.name)} (${escapeHtml(field.type)})</label>
                <input type="number" step="any" name="${escapeAttribute(field.name)}" required />
              </div>`;
          });
          
          formHtml += `</div>
            <button type="submit" class="btn primary-btn">Predict</button>
            <div id="prediction-result" class="prediction-result" style="margin-top: 10px; font-weight: bold;"></div>
          </form>`;
          
          formContainer.innerHTML = formHtml;
          
          document.getElementById("sparkPredictionForm").addEventListener("submit", async (e) => {
            e.preventDefault();
            const formData = new FormData(e.target);
            const userInput = {};
            formData.forEach((value, key) => {
              userInput[key] = value;
            });
            
            const resDiv = document.getElementById("prediction-result");
            resDiv.innerHTML = "Predicting...";
            
            try {
              const predResponse = await fetch(apiUrl("/api/spark_predict"), {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  dataset_name: activeWorkflowDataset || activeFilename,
                  model_type: actionKey, // 'classification' or 'regression'
                  user_input: userInput
                })
              });
              
              const predData = await predResponse.json();
              if (predResponse.ok && predData.status === "success") {
                resDiv.innerHTML = `Prediction: <span style="color: green;">${escapeHtml(predData.prediction)}</span>`;
              } else {
                resDiv.innerHTML = `<span style="color: red;">Error: ${escapeHtml(predData.message)}</span>`;
              }
            } catch (err) {
              resDiv.innerHTML = `<span style="color: red;">Network Error</span>`;
            }
          });
        }
      }
    }

    if (result.cleaned_file) {
      let source = uploadedSources.find((s) => s.backendName === result.cleaned_file);
      if (!source) {
        source = {
          id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
          name: result.cleaned_file,
          backendName: result.cleaned_file,
          file: null,
          size: result.cleaned_size || 0,
          type: "csv",
          indexStatus: "completed",
        };
        uploadedSources.push(source);
      }
      await activateSource(source);
    }
  } catch (error) {
    workflowOutput.innerHTML = `
      <strong>${escapeHtml(action.label)}</strong>
      <div class="workflow-error">Backend workflow is not connected.</div>
      <span>Run the Flask backend at <code>http://127.0.0.1:5501</code> and the frontend at <code>http://127.0.0.1:5500</code>.</span>
      <small>${escapeHtml(error.message)}</small>
    `;
    updateStudioResult({
      title: action.label,
      message: "Backend workflow is not connected. Run .\\run-backend.ps1 and open the frontend with .\\run-frontend.ps1.",
      status: "error",
    });
  }
}

function getResultSummaryLines(result) {
  const sourceText = result.notification || result.message || "";
  return String(sourceText)
    .split(/\n+/)
    .map((line) => line.replace(/^[-*]\s*/, "").trim())
    .filter(Boolean)
    .slice(0, 4);
}

function updateStudioResult(result) {
  if (!studioResult) {
    return;
  }

  const statusClass = result.status === "error" ? " is-error" : "";
  const lines = getResultSummaryLines(result);
  const summary = lines.length
    ? `<ul>${lines.map((line) => `<li>${escapeHtml(line)}</li>`).join("")}</ul>`
    : `<span>${escapeHtml(result.message || "Ready for the next action.")}</span>`;
  const download = result.download_url
    ? `<a class="studio-download" href="${escapeAttribute(apiUrl(result.download_url))}" download="${escapeAttribute(result.cleaned_file || 'dataset.csv')}">Download</a>`
    : "";

  studioResult.innerHTML = `
    <div class="studio-result-card${statusClass}">
      <strong>${escapeHtml(result.title || "Workflow Result")}</strong>
      ${summary}
      ${download}
      <button class="studio-detail-link" type="button" data-center-view="activity">Open details</button>
    </div>
  `;

  const detailsButton = studioResult.querySelector("[data-center-view]");
  if (detailsButton) {
    detailsButton.addEventListener("click", () => setCenterView("activity"));
  }
}

function renderInteractiveQueryEditor(dbEngine) {
  const isMongo = dbEngine === "MongoDB";
  const activeName = (activeWorkflowDataset || activeFilename || "my_dataset")
    .replace(/\.[^/.]+$/, "")
    .replace(/[^a-zA-Z0-9_]/g, "_")
    .toLowerCase();
    
  const placeholder = isMongo 
    ? `{\n  "collection": "${activeName}",\n  "query": {},\n  "limit": 50\n}` 
    : `SELECT * FROM ${activeName} LIMIT 10;`;
    
  workflowOutput.innerHTML = `
    <div class="interactive-query-editor">
      <h3>Interactive Query Editor - ${escapeHtml(dbEngine)}</h3>
      <p>Write your ${isMongo ? 'JSON' : 'SQL'} query below.</p>
      <textarea id="queryTextarea" class="query-textarea" spellcheck="false" placeholder="${escapeAttribute(placeholder)}"></textarea>
      <div class="query-actions">
        <button type="button" id="runInteractiveQuery" class="run-query-btn">Run Query</button>
      </div>
      <div id="queryResultArea" class="query-result-area"></div>
    </div>
  `;
  
  updateStudioResult({
    title: "Interactive Query",
    message: `Ready to run queries on ${dbEngine}.`,
  });

  const runBtn = document.getElementById("runInteractiveQuery");
  runBtn.addEventListener("click", async () => {
    const statement = document.getElementById("queryTextarea").value;
    const resArea = document.getElementById("queryResultArea");
    if (!statement.trim()) {
      resArea.innerHTML = '<div class="workflow-error">Please enter a query.</div>';
      return;
    }
    
    const runBtn = document.getElementById("runInteractiveQuery");
    runBtn.disabled = true;
    runBtn.textContent = "Executing...";
    resArea.innerHTML = '<div class="workflow-notification">Running query on database...</div>';
    
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 8000);

    try {
      const response = await fetch(apiUrl("/api/workflow"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          workflow: "storage",
          action: "query",
          dataset: activeWorkflowDataset || activeFilename,
          db_type: dbEngine,
          statement: statement
        }),
      });
      clearTimeout(timeoutId);
      const result = await response.json();
      if (!response.ok) {
        resArea.innerHTML = `<div class="workflow-error">Error: ${escapeHtml(result.message || "Failed to execute")}</div>`;
      } else {
        resArea.innerHTML = renderWorkflowResult(result);
      }
    } catch (error) {
      clearTimeout(timeoutId);
      const errorMsg = error.name === "AbortError"
        ? "Query timed out after 8 seconds. Please check table names and syntax."
        : error.message;
      resArea.innerHTML = `<div class="workflow-error">Error: ${escapeHtml(errorMsg)}</div>`;
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = "Run Query";
    }
  });
}

function renderWorkflowResult(result) {
  const notification = result.notification
    ? `<div class="workflow-notification">${escapeHtml(result.notification)}</div>`
    : "";
  const error = result.status === "error"
    ? `<div class="workflow-error">Workflow could not run for this dataset.</div>`
    : "";
  const summaryLines = getResultSummaryLines(result);
  const summary = summaryLines.length
    ? `<ul class="activity-summary">${summaryLines.map((line) => `<li>${escapeHtml(line)}</li>`).join("")}</ul>`
    : "";
  const download = result.download_url
    ? `<a class="download-button" href="${escapeAttribute(apiUrl(result.download_url))}" download="${escapeAttribute(result.cleaned_file || 'dataset.csv')}">Download external file</a>`
    : "";
  
  // Try parsing message if it contains HTML/Markdown already, otherwise use details/pre
  let messageHtml = "";
  if (result.message) {
    if (result.is_html_message) {
      messageHtml = `<div class="workflow-html-message" style="margin-top: 10px;">${result.message}</div>`;
    } else {
      messageHtml = `<details class="workflow-details" open><summary>Show full details</summary><pre>${escapeHtml(result.message)}</pre></details>`;
    }
  }

  return `
    <strong>${escapeHtml(result.title)}</strong>
    ${error}
    ${notification}
    ${summary}
    ${download}
    ${messageHtml}
    ${result.schema ? '<div id="prediction-form-container" style="margin-top: 20px; padding: 15px; border: 1px solid #ccc; border-radius: 8px;"></div>' : ''}
  `;
}

function connectStream() {
  if (streamConnection) {
    return;
  }

  const streamUrlValue = streamUrlInput.value.trim();
  if (!streamUrlValue) {
    streamStatus.textContent = "Paste a streaming source URL before connecting.";
    return;
  }
  const streamUrl = apiUrl(streamUrlValue);

  if (!window.EventSource) {
    streamStatus.textContent = "Streaming is not supported in this browser.";
    return;
  }

  streamedRecords = [];
  allStreamedRecords = [];
  streamErrorCount = 0;
  currentStreamSessionId = `session_${Date.now()}`;
  streamList.innerHTML = '<div class="empty-state">Waiting for records...</div>';
  streamStatus.textContent = "Connecting to stream...";
  connectStreamButton.disabled = true;
  disconnectStreamButton.disabled = false;

  streamConnection = new EventSource(streamUrl);

  streamConnection.onmessage = (event) => {
    let record = {};
    try {
      record = JSON.parse(event.data);
    } catch {
      streamStatus.textContent = "Received a stream event that was not valid JSON.";
      return;
    }

    if (record.type === "stream_error" || record.error) {
      streamStatus.textContent = record.message || record.error || "Stream source is not available.";
      streamList.innerHTML = `<div class="empty-state">${escapeHtml(streamStatus.textContent)}</div>`;
      return;
    }

    streamErrorCount = 0;
    const receivedCount = allStreamedRecords.length + 1;
    record.local_stream_count = record.stream_count || receivedCount;
    allStreamedRecords.push(record);
    streamedRecords.unshift(record);
    streamedRecords = streamedRecords.slice(0, 8);
    setActiveDatasetFromStream();
    streamStatus.textContent = `${allStreamedRecords.length.toLocaleString()} live record${allStreamedRecords.length === 1 ? "" : "s"} captured.`;
    renderStreamRecords();
    captureStreamRecord(record, streamUrl);
  };

  streamConnection.onerror = () => {
    streamErrorCount += 1;
    if (allStreamedRecords.length) {
      streamStatus.textContent = `Stream paused after ${allStreamedRecords.length.toLocaleString()} captured record${allStreamedRecords.length === 1 ? "" : "s"}.`;
    } else {
      streamStatus.textContent = streamErrorCount >= 2
        ? "Stream unavailable. Check the stream URL or start the Flask backend."
        : "Waiting for the stream source to respond...";
    }
    if (streamErrorCount >= 2) {
      disconnectStream({ preserveStatus: true });
    }
  };
}

async function captureStreamRecord(record, sourceUrl) {
  try {
    const sinkSelect = document.getElementById("streamSinkSelect");
    const targetSink = sinkSelect ? sinkSelect.value : "csv";
    const response = await fetch(apiUrl("/api/stream/capture"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        record,
        source_url: sourceUrl,
        session_id: currentStreamSessionId,
        target_sink: targetSink,
      }),
    });
    if (!response.ok) {
      return;
    }
    const result = await response.json();
    if (result.sink_feedback && result.sink_feedback.length) {
      const sinkInfo = result.sink_feedback.join(", ");
      const streamStatusElem = document.getElementById("streamStatus");
      if (streamStatusElem && !streamStatusElem.textContent.includes(sinkInfo)) {
        streamStatusElem.title = `Sinking records to: ${sinkInfo}`;
      }
    }
    const artifact = result.pipeline_artifact;
    if (artifact?.filename) {
      addOrUpdatePipelineSource({
        name: artifact.filename,
        backendName: artifact.filename,
        size: artifact.size_bytes || 0,
        type: "stream",
      });
      setActiveWorkflowDataset(artifact.filename, "live stream capture");
      renderSources();
    }
  } catch (error) {
    console.error("Unable to capture stream record in pipeline:", error);
  }
}

function addOrUpdatePipelineSource(source) {
  const existing = uploadedSources.find((item) => item.backendName === source.backendName);
  if (existing) {
    existing.size = source.size || existing.size;
    existing.type = source.type || existing.type;
    return;
  }
  uploadedSources.push({
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
    name: source.name,
    backendName: source.backendName,
    size: source.size || 0,
    type: source.type || "csv",
  });
}

function setActiveDatasetFromStream() {
  if (!allStreamedRecords.length) {
    return;
  }
  const headers = [];
  allStreamedRecords.forEach((record) => {
    Object.keys(record).forEach((key) => {
      if (!headers.includes(key)) {
        headers.push(key);
      }
    });
  });
  activeDataset = profileDataset(headers, allStreamedRecords);
  renderDashboard();
}

function disconnectStream(options = {}) {
  if (streamConnection) {
    streamConnection.close();
    streamConnection = null;
  }

  connectStreamButton.disabled = false;
  disconnectStreamButton.disabled = true;
  if (!options.preserveStatus && allStreamedRecords.length) {
    streamStatus.textContent = `Stream stopped after ${allStreamedRecords.length.toLocaleString()} records.`;
  }
}

function renderStreamRecords() {
  if (!streamedRecords.length) {
    streamList.innerHTML = '<div class="empty-state">Incoming records will appear here.</div>';
    return;
  }

  streamList.innerHTML = streamedRecords
    .map(
      (record) => `
        <article class="stream-record">
          <strong>Record ${escapeHtml(record.local_stream_count || record.stream_count || "N/A")}: Patient ${escapeHtml(record.patient_nbr || "N/A")}</strong>
          <span>Age ${escapeHtml(record.age || "N/A")} &middot; ${escapeHtml(record.gender || "Unknown")} &middot; time in hospital ${escapeHtml(record.time_in_hospital || "N/A")} &middot; readmitted ${escapeHtml(record.readmitted || "N/A")}</span>
        </article>
      `,
    )
    .join("");
}

function parseCsv(text) {
  const rows = [];
  let row = [];
  let field = "";
  let inQuotes = false;
  const delimiter = detectDelimiter(text);

  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const nextChar = text[index + 1];

    if (char === '"' && inQuotes && nextChar === '"') {
      field += '"';
      index += 1;
    } else if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === delimiter && !inQuotes) {
      row.push(field.trim());
      field = "";
    } else if ((char === "\n" || char === "\r") && !inQuotes) {
      if (char === "\r" && nextChar === "\n") {
        index += 1;
      }
      row.push(field.trim());
      if (row.some((value) => value !== "")) {
        rows.push(row);
      }
      row = [];
      field = "";
    } else {
      field += char;
    }
  }

  row.push(field.trim());
  if (row.some((value) => value !== "")) {
    rows.push(row);
  }

  if (!rows.length) {
    return { headers: [], rows: [] };
  }

  const rawHeaders = [...rows[0]];
  const maxColumnCount = rows.reduce((max, currentRow) => Math.max(max, currentRow.length), rawHeaders.length);
  while (rawHeaders.length < maxColumnCount) {
    rawHeaders.push(`Column ${rawHeaders.length + 1}`);
  }

  const headers = normalizeHeaders(rawHeaders);
  const dataRows = rows.slice(1).map((values) => {
    const record = {};
    headers.forEach((header, index) => {
      record[header] = values[index] ?? "";
    });
    return record;
  });

  return { headers, rows: dataRows };
}

function normalizeHeaders(rawHeaders) {
  const seen = new Map();
  return rawHeaders.map((header, index) => {
    const baseName = header.trim() || `Column ${index + 1}`;
    const previousCount = seen.get(baseName) || 0;
    seen.set(baseName, previousCount + 1);
    return previousCount ? `${baseName} ${previousCount + 1}` : baseName;
  });
}

function profileDataset(headers, rows) {
  let missingTotal = 0;

  const profiles = headers.map((header) => {
    const values = rows.map((row) => row[header] ?? "");
    const presentValues = values.filter((value) => !isMissingValue(value));
    const missing = values.length - presentValues.length;
    const numericValues = presentValues.map(toNumber).filter((value) => Number.isFinite(value));
    const isNumeric = presentValues.length > 0 && numericValues.length / presentValues.length >= 0.85;
    const unique = new Set(presentValues).size;
    missingTotal += missing;

    if (isNumeric) {
      const sorted = [...numericValues].sort((a, b) => a - b);
      const sum = numericValues.reduce((total, value) => total + value, 0);
      const mean = sum / numericValues.length;
      return {
        name: header,
        type: "numeric",
        missing,
        unique,
        values,
        numericValues,
        min: sorted[0],
        max: sorted[sorted.length - 1],
        mean,
        median: median(sorted),
        stdDev: standardDeviation(numericValues, mean),
      };
    }

    const counts = countValues(presentValues);
    const top = counts[0] || { label: "N/A", count: 0 };
    return {
      name: header,
      type: "categorical",
      missing,
      unique,
      values,
      counts,
      top,
    };
  });

  return { headers, rows, profiles, missingTotal };
}

function isMissingValue(value) {
  const normalized = String(value).trim().toLowerCase();
  return ["", "?", "na", "n/a", "null", "none", "nan"].includes(normalized);
}

function renderDashboard() {
  const { headers, rows, profiles, missingTotal } = activeDataset;
  rowCount.textContent = rows.length.toLocaleString();
  columnCount.textContent = headers.length.toLocaleString();
  numericCount.textContent = profiles.filter((profile) => profile.type === "numeric").length.toLocaleString();
  missingCount.textContent = missingTotal.toLocaleString();

  renderColumnTable();
  renderColumnOptions();
  renderPreview();
  renderInsights();
  updatePrimaryKeySelectOptions(headers || [], true);

  if (profiles.length) {
    renderSelectedColumn(profiles[0].name);
  }
}

function resetDashboard(customMessage) {
  activeDataset = { headers: [], rows: [], profiles: [], missingTotal: 0 };
  featureAnalysisData = null;
  rowCount.textContent = "0";
  columnCount.textContent = "0";
  numericCount.textContent = "0";
  missingCount.textContent = "0";
  columnSelector.innerHTML = "";
  if (analysisTargetSelect) analysisTargetSelect.innerHTML = `<option value="">(Select a target feature)</option>`;
  if (runAnalysisBtn) runAnalysisBtn.disabled = true;
  selectedColumnName.textContent = "No column selected";
  updatePrimaryKeySelectOptions([], true);
  const msg = customMessage || "Visualization supports CSV and Excel files.";
  statsList.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  columnTable.innerHTML = `<tr><td colspan="5" class="empty-cell">${escapeHtml(msg)}</td></tr>`;
  previewTable.innerHTML = `<tbody><tr><td class="empty-cell">${escapeHtml(msg)}</td></tr></tbody>`;
  insightList.innerHTML = `<li>${escapeHtml(msg)}</li>`;
  if (distStage) distStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (heatmapStage) heatmapStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (corrRankingsStage) corrRankingsStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (miStage) miStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (singleModelTableStage) singleModelTableStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (singleModelChartStage) singleModelChartStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  if (integratedSummaryStage) integratedSummaryStage.innerHTML = `<div class="empty-state">${escapeHtml(msg)}</div>`;
  chartTitle.textContent = "Chart preview";
  hideChart();
}

function renderColumnTable() {
  const { profiles } = activeDataset;
  if (!profiles.length) {
    return;
  }

  columnTable.innerHTML = profiles
    .map((profile) => {
      const summary = profile.type === "numeric" ? formatNumber(profile.mean) : `${escapeHtml(profile.top.label)} (${profile.top.count})`;
      return `
        <tr>
          <td><strong>${escapeHtml(profile.name)}</strong></td>
          <td><span class="type-pill">${profile.type}</span></td>
          <td>${profile.missing.toLocaleString()}</td>
          <td>${profile.unique.toLocaleString()}</td>
          <td>${summary}</td>
        </tr>
      `;
    })
    .join("");
}

function renderColumnOptions() {
  columnSelector.innerHTML = activeDataset.profiles
    .map((profile) => `<option value="${escapeAttribute(profile.name)}">${escapeHtml(profile.name)}</option>`)
    .join("");
}

function renderSelectedColumn(columnName) {
  const profile = activeDataset.profiles.find((item) => item.name === columnName);
  if (!profile) {
    return;
  }

  columnSelector.value = profile.name;
  selectedColumnName.textContent = profile.name;
  chartTitle.textContent = `${profile.name} ${profile.type === "numeric" ? "histogram" : "frequency chart"}`;

  if (profile.type === "numeric") {
    statsList.innerHTML = [
      ["Type", "Numeric"],
      ["Missing", profile.missing.toLocaleString()],
      ["Unique", profile.unique.toLocaleString()],
      ["Mean", formatNumber(profile.mean)],
      ["Median", formatNumber(profile.median)],
      ["Std. Dev.", formatNumber(profile.stdDev)],
      ["Range", `${formatNumber(profile.min)} to ${formatNumber(profile.max)}`],
    ]
      .map(renderStatRow)
      .join("");
    drawHistogram(profile);
  } else {
    statsList.innerHTML = [
      ["Type", "Categorical"],
      ["Missing", profile.missing.toLocaleString()],
      ["Unique", profile.unique.toLocaleString()],
      ["Top Value", profile.top.label],
      ["Top Count", profile.top.count.toLocaleString()],
    ]
      .map(renderStatRow)
      .join("");
    drawBarChart(profile);
  }
}

function renderStatRow([label, value]) {
  return `
    <div class="stat-row">
      <span>${escapeHtml(label)}</span>
      <strong>${escapeHtml(String(value))}</strong>
    </div>
  `;
}

function renderPreview() {
  const { headers, rows } = activeDataset;
  if (!headers.length) {
    return;
  }

  const headerRow = headers.map((header) => `<th>${escapeHtml(header)}</th>`).join("");
  const bodyRows = rows
    .slice(0, 10)
    .map((row) => `<tr>${headers.map((header) => `<td>${escapeHtml(row[header] || "")}</td>`).join("")}</tr>`)
    .join("");

  previewTable.innerHTML = `
    <thead><tr>${headerRow}</tr></thead>
    <tbody>${bodyRows}</tbody>
  `;
}

function renderInsights() {
  const { profiles, rows, missingTotal } = activeDataset;
  if (!profiles.length) {
    return;
  }

  const numericProfiles = profiles.filter((profile) => profile.type === "numeric");
  const highMissing = profiles
    .filter((profile) => rows.length && profile.missing / rows.length >= 0.2)
    .map((profile) => profile.name);

  const insights = [
    `${profiles.length} columns profiled across ${rows.length.toLocaleString()} rows.`,
    `${numericProfiles.length} numeric field${numericProfiles.length === 1 ? "" : "s"} available for summary statistics.`,
    missingTotal ? `${missingTotal.toLocaleString()} blank cells detected across the dataset.` : "No blank cells detected in the parsed rows.",
  ];

  if (highMissing.length) {
    insights.push(`Columns with 20% or more missing values: ${highMissing.join(", ")}.`);
  }

  insightList.innerHTML = insights.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
}

function drawHistogram(profile) {
  const values = profile.numericValues;
  if (!values.length) {
    hideChart();
    return;
  }

  const exactCounts = countValues(values.map((value) => formatNumber(value)));
  if (values.length <= 5 || exactCounts.length <= 5) {
    drawBars(exactCounts, varColor("--accent"));
    return;
  }

  const min = profile.min;
  const max = profile.max;
  const bucketCount = getHistogramBucketCount(values);
  const bucketSize = max === min ? 1 : (max - min) / bucketCount;
  const buckets = Array.from({ length: bucketCount }, (_, index) => ({
    label: `${formatNumber(min + bucketSize * index)} to ${formatNumber(min + bucketSize * (index + 1))}`,
    count: 0,
  }));

  values.forEach((value) => {
    const bucketIndex = max === min ? 0 : Math.min(bucketCount - 1, Math.floor((value - min) / bucketSize));
    buckets[bucketIndex].count += 1;
  });

  drawBars(buckets, varColor("--accent"));
}

function drawBarChart(profile) {
  const bars = getCategoricalBars(profile.counts, 10);
  if (!bars.length) {
    hideChart();
    return;
  }

  drawBars(bars, varColor("--blue"));
}

function drawBars(bars, color) {
  chartCanvas.style.display = "block";
  chartEmpty.style.display = "none";

  const canvasBox = chartCanvas.getBoundingClientRect();
  const parentWidth = chartCanvas.parentElement?.clientWidth || 0;
  const cssWidth = Math.max(320, Math.floor(canvasBox.width || parentWidth || 760));
  const dpr = window.devicePixelRatio || 1;
  chartCanvas.width = Math.floor(cssWidth * dpr);
  chartCanvas.height = Math.floor(380 * dpr);
  chartContext.setTransform(dpr, 0, 0, dpr, 0, 0);

  const width = chartCanvas.width / dpr;
  const height = chartCanvas.height / dpr;
  const padding = { top: 28, right: 28, bottom: 92, left: 70 };
  const chartWidth = width - padding.left - padding.right;
  const chartHeight = height - padding.top - padding.bottom;
  const maxCount = Math.max(...bars.map((bar) => bar.count), 1);
  const gap = 12;
  const barWidth = Math.max(12, (chartWidth - gap * (bars.length - 1)) / bars.length);

  chartContext.clearRect(0, 0, width, height);
  chartContext.fillStyle = "#fbfdfc";
  chartContext.fillRect(0, 0, width, height);

  drawYAxis(maxCount, padding, chartWidth, chartHeight);

  chartContext.strokeStyle = "#8aa19b";
  chartContext.lineWidth = 1;
  chartContext.beginPath();
  chartContext.moveTo(padding.left, padding.top);
  chartContext.lineTo(padding.left, padding.top + chartHeight);
  chartContext.lineTo(padding.left + chartWidth, padding.top + chartHeight);
  chartContext.stroke();

  chartContext.font = "700 13px Inter, system-ui, sans-serif";
  chartContext.textAlign = "center";

  bars.forEach((bar, index) => {
    const x = padding.left + index * (barWidth + gap);
    const barHeight = (bar.count / maxCount) * chartHeight;
    const y = padding.top + chartHeight - barHeight;

    drawRoundedBar(x, y, barWidth, barHeight, color);
    chartContext.fillStyle = "#17211f";
    chartContext.fillText(formatCompactNumber(bar.count), x + barWidth / 2, Math.max(18, y - 8));
    chartContext.save();
    chartContext.translate(x + barWidth / 2, padding.top + chartHeight + 18);
    chartContext.rotate(-0.62);
    chartContext.fillStyle = "#263632";
    chartContext.font = "700 12px Inter, system-ui, sans-serif";
    chartContext.fillText(truncateLabel(bar.label), 0, 0);
    chartContext.restore();
  });
}

function getCategoricalBars(counts, limit) {
  if (counts.length <= limit) {
    return counts;
  }

  const visible = counts.slice(0, limit - 1);
  const otherCount = counts.slice(limit - 1).reduce((total, item) => total + item.count, 0);
  return [...visible, { label: "Other", count: otherCount }];
}

function detectDelimiter(text) {
  const firstLine = text.split(/\r?\n/, 1)[0] || "";
  const delimiters = [",", "\t", ";", "|"];
  let bestDelimiter = ",";
  let bestCount = 0;

  delimiters.forEach((delimiter) => {
    const count = countDelimiterOutsideQuotes(firstLine, delimiter);
    if (count > bestCount) {
      bestDelimiter = delimiter;
      bestCount = count;
    }
  });

  return bestDelimiter;
}

function countDelimiterOutsideQuotes(line, delimiter) {
  let count = 0;
  let inQuotes = false;

  for (let index = 0; index < line.length; index += 1) {
    const char = line[index];
    const nextChar = line[index + 1];

    if (char === '"' && inQuotes && nextChar === '"') {
      index += 1;
    } else if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === delimiter && !inQuotes) {
      count += 1;
    }
  }

  return count;
}

function drawYAxis(maxCount, padding, chartWidth, chartHeight) {
  const tickCount = 4;
  chartContext.textAlign = "right";
  chartContext.textBaseline = "middle";
  chartContext.font = "700 12px Inter, system-ui, sans-serif";

  for (let index = 0; index <= tickCount; index += 1) {
    const ratio = index / tickCount;
    const value = Math.round(maxCount * (1 - ratio));
    const y = padding.top + chartHeight * ratio;

    chartContext.strokeStyle = index === tickCount ? "#8aa19b" : "#e4ece9";
    chartContext.lineWidth = 1;
    chartContext.beginPath();
    chartContext.moveTo(padding.left, y);
    chartContext.lineTo(padding.left + chartWidth, y);
    chartContext.stroke();

    chartContext.fillStyle = "#263632";
    chartContext.fillText(value.toLocaleString(), padding.left - 10, y);
  }

  chartContext.textBaseline = "alphabetic";
}

function drawRoundedBar(x, y, width, height, color) {
  const radius = Math.min(6, width / 2, height);
  chartContext.fillStyle = color;
  chartContext.beginPath();
  chartContext.moveTo(x, y + height);
  chartContext.lineTo(x, y + radius);
  chartContext.quadraticCurveTo(x, y, x + radius, y);
  chartContext.lineTo(x + width - radius, y);
  chartContext.quadraticCurveTo(x + width, y, x + width, y + radius);
  chartContext.lineTo(x + width, y + height);
  chartContext.closePath();
  chartContext.fill();
}

function getHistogramBucketCount(values) {
  if (values.length < 2) {
    return 1;
  }

  if (values.length <= 5) {
    return values.length;
  }

  const sorted = [...values].sort((a, b) => a - b);
  const q1 = percentile(sorted, 0.25);
  const q3 = percentile(sorted, 0.75);
  const iqr = q3 - q1;
  const min = sorted[0];
  const max = sorted[sorted.length - 1];

  if (max === min) {
    return 1;
  }

  if (iqr > 0) {
    const binWidth = (2 * iqr) / Math.cbrt(values.length);
    if (binWidth > 0) {
      return clamp(Math.ceil((max - min) / binWidth), 2, 14);
    }
  }

  return clamp(Math.ceil(Math.log2(values.length) + 1), 2, 14);
}

function percentile(sortedValues, ratio) {
  const index = (sortedValues.length - 1) * ratio;
  const lower = Math.floor(index);
  const upper = Math.ceil(index);
  const weight = index - lower;
  return sortedValues[lower] * (1 - weight) + sortedValues[upper] * weight;
}

function estimateDuplicateRows(rows) {
  const seen = new Set();
  let duplicates = 0;

  rows.forEach((row) => {
    const signature = JSON.stringify(row);
    if (seen.has(signature)) {
      duplicates += 1;
    } else {
      seen.add(signature);
    }
  });

  return duplicates;
}

function redrawActiveChart() {
  const selectedColumn = columnSelector.value;
  if (!selectedColumn || !activeDataset.profiles.length) {
    return;
  }

  window.requestAnimationFrame(() => renderSelectedColumn(selectedColumn));
}

function hideChart() {
  chartCanvas.style.display = "none";
  chartEmpty.style.display = "grid";
}

function countValues(values) {
  const map = new Map();
  values.forEach((value) => {
    map.set(value, (map.get(value) || 0) + 1);
  });
  return [...map.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

function toNumber(value) {
  if (typeof value !== "string") {
    return Number(value);
  }
  return Number(value.replace(/[$,%]/g, "").replace(/,/g, ""));
}

function median(sortedValues) {
  const midpoint = Math.floor(sortedValues.length / 2);
  if (sortedValues.length % 2) {
    return sortedValues[midpoint];
  }
  return (sortedValues[midpoint - 1] + sortedValues[midpoint]) / 2;
}

function standardDeviation(values, mean) {
  if (values.length < 2) {
    return 0;
  }
  const variance = values.reduce((total, value) => total + (value - mean) ** 2, 0) / (values.length - 1);
  return Math.sqrt(variance);
}

function formatNumber(value) {
  if (!Number.isFinite(value)) {
    return "N/A";
  }
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: 2,
  }).format(value);
}

function formatCompactNumber(value) {
  return new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(value);
}

function formatBytes(bytes) {
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function truncateLabel(label) {
  const text = String(label);
  return text.length > 16 ? `${text.slice(0, 14)}...` : text;
}

function varColor(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function escapeAttribute(value) {
  return escapeHtml(value).replace(/`/g, "&#096;");
}

async function refreshAiHealth() {
  if (!aiHealth) return;
  try {
    const params = activeWorkflowDataset ? `?active_file=${encodeURIComponent(activeWorkflowDataset)}` : "";
    const response = await fetch(apiUrl(`/api/ai-health${params}`));
    const health = await response.json();
    const failedIndex = health.vector_store?.active_index_status === "failed";
    const ready = health.ollama?.available && health.vector_store?.available && !failedIndex;
    aiHealth.classList.toggle("is-ready", ready);
    aiHealth.classList.toggle("is-degraded", !ready);
    const activeChunks = health.vector_store?.active_chunk_count ?? health.vector_store?.chunk_count ?? 0;
    const totalChunks = health.vector_store?.total_chunk_count ?? activeChunks;
    const activeIndexStatus = health.vector_store?.active_index_status;
    aiHealth.title = `Active file chunks: ${Number(activeChunks).toLocaleString()} · Total indexed chunks: ${Number(totalChunks).toLocaleString()}`;
    const readyText = activeIndexStatus === "failed"
      ? "File indexing failed · File overview is still available"
      : activeIndexStatus === "queued" || activeIndexStatus === "indexing"
      ? `AI indexing · ${activeIndexStatus}`
      : health.vector_store?.active_file && Number(activeChunks) === 0
      ? "File has no indexed chunks · File overview is available"
      : `AI ready · ${Number(activeChunks).toLocaleString()} active chunks`;
    aiHealth.querySelector("span:last-child").textContent = ready || failedIndex
      ? readyText
      : health.vector_store?.error || "AI setup required";
  } catch {
    aiHealth.classList.add("is-degraded");
    aiHealth.querySelector("span:last-child").textContent = "AI services unavailable";
    aiHealth.title = "Unable to reach the Flask backend AI health endpoint.";
  }
}

async function refreshIndexStatus() {
  try {
    const response = await fetch(apiUrl("/api/index-status"));
    if (!response.ok) return;
    const status = await response.json();
    const byFilename = new Map((status.sources || []).map((source) => [source.filename, source.status]));
    let changed = false;
    uploadedSources.forEach((source) => {
      const nextStatus = byFilename.get(source.backendName || source.name);
      if (nextStatus && source.indexStatus !== nextStatus) {
        source.indexStatus = nextStatus;
        changed = true;
      }
    });
    if (changed) renderSources();
  } catch {
    // The existing non-AI workspace remains usable when indexing is offline.
  }
}

refreshAiHealth();
refreshIndexStatus();
window.setInterval(refreshAiHealth, 300000); //300000 ms = 5 minutes 
window.setInterval(refreshIndexStatus, 4000); //Pulling interval is 4 seconds

// ==========================================================================
// ADVANCED FEATURE ANALYSIS & VISUALIZATIONS
// ==========================================================================
let featureAnalysisData = null;
let activeAnalysisSubtab = "overview";
let candidateFeaturesList = [];
let selectedPredictorFeatures = new Set();

const analysisTargetSelect = document.querySelector("#analysisTargetSelect");
const runAnalysisBtn = document.querySelector("#runAnalysisBtn");
const analysisTabs = document.querySelectorAll("[data-analysis-tab]");
const analysisSubpanels = document.querySelectorAll("[data-analysis-panel]");
const distFeatureSelect = document.querySelector("#distFeatureSelect");
const distStage = document.querySelector("#distStage");
const heatmapStage = document.querySelector("#heatmapStage");
const corrRankingsStage = document.querySelector("#corrRankingsStage");
const miStage = document.querySelector("#miStage");
const miTargetBadge = document.querySelector("#miTargetBadge");
const singleModelTableStage = document.querySelector("#singleModelTableStage");
const singleModelChartStage = document.querySelector("#singleModelChartStage");
const integratedSummaryStage = document.querySelector("#integratedSummaryStage");

// Multi-feature selector DOM
const featureSelectorTrigger = document.querySelector("#featureSelectorTrigger");
const featureSelectorDropdown = document.querySelector("#featureSelectorDropdown");
const featureSelectorSummary = document.querySelector("#featureSelectorSummary");
const featureSearchInput = document.querySelector("#featureSearchInput");
const featureCheckboxList = document.querySelector("#featureCheckboxList");
const selectAllFeaturesBtn = document.querySelector("#selectAllFeaturesBtn");
const deselectAllFeaturesBtn = document.querySelector("#deselectAllFeaturesBtn");
const selectRecommendedBtn = document.querySelector("#selectRecommendedBtn");

// Rating Info Modal DOM
const ratingInfoModal = document.querySelector("#ratingInfoModal");
const closeRatingModalBtn = document.querySelector("#closeRatingModalBtn");
const dismissRatingModalBtn = document.querySelector("#dismissRatingModalBtn");

if (closeRatingModalBtn) {
  closeRatingModalBtn.addEventListener("click", () => ratingInfoModal?.classList.add("is-hidden"));
}
if (dismissRatingModalBtn) {
  dismissRatingModalBtn.addEventListener("click", () => ratingInfoModal?.classList.add("is-hidden"));
}
if (ratingInfoModal) {
  ratingInfoModal.addEventListener("click", (e) => {
    if (e.target === ratingInfoModal) ratingInfoModal.classList.add("is-hidden");
  });
}

// Integrated Scorecard Info Modal DOM
const integratedScorecardInfoModal = document.querySelector("#integratedScorecardInfoModal");
const integratedScorecardInfoBtn = document.querySelector("#integratedScorecardInfoBtn");
const closeIntegratedModalBtn = document.querySelector("#closeIntegratedModalBtn");
const dismissIntegratedModalBtn = document.querySelector("#dismissIntegratedModalBtn");

if (integratedScorecardInfoBtn) {
  integratedScorecardInfoBtn.addEventListener("click", () => {
    integratedScorecardInfoModal?.classList.remove("is-hidden");
  });
}
if (closeIntegratedModalBtn) {
  closeIntegratedModalBtn.addEventListener("click", () => integratedScorecardInfoModal?.classList.add("is-hidden"));
}
if (dismissIntegratedModalBtn) {
  dismissIntegratedModalBtn.addEventListener("click", () => integratedScorecardInfoModal?.classList.add("is-hidden"));
}
if (integratedScorecardInfoModal) {
  integratedScorecardInfoModal.addEventListener("click", (e) => {
    if (e.target === integratedScorecardInfoModal) integratedScorecardInfoModal.classList.add("is-hidden");
  });
}

// Subtab switcher
analysisTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    switchAnalysisSubtab(tab.dataset.analysisTab);
  });
});

function switchAnalysisSubtab(tabKey) {
  activeAnalysisSubtab = tabKey;
  analysisTabs.forEach((t) => t.classList.toggle("is-active", t.dataset.analysisTab === tabKey));
  analysisSubpanels.forEach((p) => p.classList.toggle("is-active", p.dataset.analysisPanel === tabKey));

  if (featureAnalysisData) {
    if (tabKey === "distribution") renderDistributionTab(featureAnalysisData);
    else if (tabKey === "correlation") renderCorrelationTab(featureAnalysisData);
    else if (tabKey === "mutual_info") renderMutualInfoTab(featureAnalysisData);
    else if (tabKey === "single_models") renderSingleModelsTab(featureAnalysisData);
    else if (tabKey === "integrated") renderIntegratedTab(featureAnalysisData);
  }
}

if (runAnalysisBtn) {
  runAnalysisBtn.addEventListener("click", () => runFeatureAnalysis());
}

if (distFeatureSelect) {
  distFeatureSelect.addEventListener("change", () => {
    if (featureAnalysisData) {
      renderSelectedDistribution(featureAnalysisData, distFeatureSelect.value);
    }
  });
}

// Feature selector events
if (featureSelectorTrigger) {
  featureSelectorTrigger.addEventListener("click", (e) => {
    e.stopPropagation();
    const isHidden = featureSelectorDropdown.classList.contains("is-hidden");
    featureSelectorDropdown.classList.toggle("is-hidden", !isHidden);
    featureSelectorTrigger.setAttribute("aria-expanded", isHidden ? "true" : "false");
    if (isHidden && featureSearchInput) {
      featureSearchInput.focus();
    }
  });
}

document.addEventListener("click", (e) => {
  if (featureSelectorDropdown && !featureSelectorDropdown.contains(e.target) && e.target !== featureSelectorTrigger && !featureSelectorTrigger?.contains(e.target)) {
    featureSelectorDropdown.classList.add("is-hidden");
    featureSelectorTrigger?.setAttribute("aria-expanded", "false");
  }
});

if (featureSearchInput) {
  featureSearchInput.addEventListener("input", () => {
    updateFeatureCheckboxesUI();
  });
}

if (selectAllFeaturesBtn) {
  selectAllFeaturesBtn.addEventListener("click", () => {
    const currentTarget = analysisTargetSelect ? analysisTargetSelect.value : "";
    candidateFeaturesList.forEach((f) => {
      if (f.name !== currentTarget) selectedPredictorFeatures.add(f.name);
    });
    updateFeatureCheckboxesUI();
  });
}

if (deselectAllFeaturesBtn) {
  deselectAllFeaturesBtn.addEventListener("click", () => {
    selectedPredictorFeatures.clear();
    updateFeatureCheckboxesUI();
  });
}

if (selectRecommendedBtn) {
  selectRecommendedBtn.addEventListener("click", () => {
    const currentTarget = analysisTargetSelect ? analysisTargetSelect.value : "";
    selectedPredictorFeatures.clear();
    candidateFeaturesList.forEach((f) => {
      if (f.name !== currentTarget && f.is_recommended) {
        selectedPredictorFeatures.add(f.name);
      }
    });
    updateFeatureCheckboxesUI();
  });
}

if (analysisTargetSelect) {
  analysisTargetSelect.addEventListener("change", () => {
    const newTarget = analysisTargetSelect.value;
    if (candidateFeaturesList.length) {
      selectedPredictorFeatures.delete(newTarget);
      updateFeatureCheckboxesUI();
    }
  });
}

function populateFeatureSelector(features, currentTarget) {
  candidateFeaturesList = features || [];
  const currentFeatureNames = new Set(candidateFeaturesList.map((f) => f.name));
  
  // Check if existing selections are valid for this feature set
  const hasValidSelections = selectedPredictorFeatures.size > 0 &&
    Array.from(selectedPredictorFeatures).some((name) => currentFeatureNames.has(name));

  if (!hasValidSelections) {
    selectedPredictorFeatures.clear();
    candidateFeaturesList.forEach((f) => {
      if (f.name !== currentTarget && f.is_recommended) {
        selectedPredictorFeatures.add(f.name);
      }
    });
    if (selectedPredictorFeatures.size === 0) {
      candidateFeaturesList.forEach((f) => {
        if (f.name !== currentTarget) selectedPredictorFeatures.add(f.name);
      });
    }
  } else {
    // Remove target and any stale names that are not in this dataset
    selectedPredictorFeatures.delete(currentTarget);
    Array.from(selectedPredictorFeatures).forEach((name) => {
      if (!currentFeatureNames.has(name)) selectedPredictorFeatures.delete(name);
    });
  }

  updateFeatureCheckboxesUI();
}

function updateFeatureCheckboxesUI() {
  if (!featureCheckboxList) return;
  const currentTarget = analysisTargetSelect ? analysisTargetSelect.value : "";
  const filterQuery = (featureSearchInput?.value || "").toLowerCase().trim();

  let html = "";
  const availableFeatures = candidateFeaturesList.filter((f) => f.name !== currentTarget);
  let visibleCount = 0;

  availableFeatures.forEach((feat) => {
    const isChecked = selectedPredictorFeatures.has(feat.name);
    const matchesSearch = !filterQuery || feat.name.toLowerCase().includes(filterQuery);
    if (matchesSearch) visibleCount++;
    const displayStyle = matchesSearch ? "flex" : "none";
    const typeClass = feat.is_identifier ? "type-pill-id" : (feat.type === "Numeric" ? "type-pill-numeric" : "type-pill-cat");
    const idNotice = feat.is_identifier ? ` <span class="id-warning-badge" title="High-cardinality or record identifier (risk of data leakage)">⚠️ ID Key</span>` : "";

    html += `
      <label class="feature-checkbox-item" style="display: ${displayStyle};" title="${escapeAttribute(feat.name)} (${feat.type})">
        <input type="checkbox" value="${escapeAttribute(feat.name)}"${isChecked ? " checked" : ""} data-feat-checkbox />
        <span class="feat-name-label">${escapeHtml(feat.name)}${idNotice}</span>
        <span class="type-pill ${typeClass}">${escapeHtml(feat.type || "Feature")}</span>
      </label>
    `;
  });

  if (!availableFeatures.length) {
    html = `<div class="empty-state-sm">No predictor features available.</div>`;
  } else if (filterQuery && visibleCount === 0) {
    html += `<div class="empty-state-sm">No features match "${escapeHtml(filterQuery)}".</div>`;
  }

  featureCheckboxList.innerHTML = html;

  featureCheckboxList.querySelectorAll("[data-feat-checkbox]").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) {
        selectedPredictorFeatures.add(cb.value);
      } else {
        selectedPredictorFeatures.delete(cb.value);
      }
      updateSummaryBadge(availableFeatures.length);
    });
  });

  updateSummaryBadge(availableFeatures.length);
}

function updateSummaryBadge(totalCount) {
  if (!featureSelectorSummary) return;
  const count = selectedPredictorFeatures.size;
  if (count === 0) {
    featureSelectorSummary.textContent = "No features selected (Select at least 1)";
  } else if (count === totalCount) {
    featureSelectorSummary.textContent = `All ${totalCount} Features Selected`;
  } else {
    featureSelectorSummary.textContent = `${count} of ${totalCount} Features Selected`;
  }
}

async function loadCandidateTargets(filename) {
  if (!analysisTargetSelect) return;
  
  // Instant fallback from active client-side dataset while waiting for backend
  if (activeDataset && activeDataset.headers && activeDataset.headers.length > 0) {
    populateDefaultTargetOptions();
  }

  try {
    const res = await fetch(apiUrl(`/api/feature-analysis/targets?filename=${encodeURIComponent(filename)}`));
    if (!res.ok) {
      populateDefaultTargetOptions();
      return;
    }
    const data = await res.json();
    const targets = data.candidate_targets || [];
    const features = data.candidate_features || [];
    if (!targets.length) {
      populateDefaultTargetOptions();
      return;
    }

    let html = "";
    targets.forEach((tgt, idx) => {
      const isRec = tgt.is_recommended ? " (Recommended)" : "";
      const selected = idx === 0 ? " selected" : "";
      html += `<option value="${escapeAttribute(tgt.name)}"${selected}>${escapeHtml(tgt.name)}${isRec} [${tgt.type}]</option>`;
    });
    analysisTargetSelect.innerHTML = html;

    populateFeatureSelector(features, targets[0]?.name);

    if (runAnalysisBtn) runAnalysisBtn.disabled = false;
  } catch {
    populateDefaultTargetOptions();
  }
}

function isIdentifierFeature(colName, uniqueCount, totalRows) {
  const colLower = String(colName).toLowerCase().trim();
  if (uniqueCount === 0) return true;

  // True primary keys and unique identifiers
  const strongIdNames = new Set([
    "patient_nbr", "patient_id", "encounter_id", "encounter",
    "mrn", "row_id", "record_id", "id", "uuid", "guid", "ssn",
    "user_id", "customer_id"
  ]);
  if (strongIdNames.has(colLower)) {
    return true;
  }

  const isIdSuffix = colLower.endsWith("_id") || colLower.endsWith("_nbr") || colLower.endsWith("_num") || colLower.endsWith("_key");
  // High cardinality discrete ID suffix
  if (isIdSuffix && (uniqueCount > 40 || (totalRows > 0 && (uniqueCount / totalRows) >= 0.30))) {
    return true;
  }

  // Very high cardinality non-continuous index-like column
  if (totalRows > 30 && (uniqueCount / totalRows >= 0.85)) {
    return true;
  }

  return false;
}

function populateDefaultTargetOptions() {
  if (!analysisTargetSelect) return;
  if (activeDataset && activeDataset.headers && activeDataset.headers.length > 0) {
    const headers = activeDataset.headers;
    const totalRows = activeDataset.rows?.length || 0;
    
    // Identify likely targets using standard keywords
    const targetCandidates = headers.filter((h) => {
      const lower = h.toLowerCase();
      const prof = activeDataset.profiles?.find((p) => p.name === h);
      const isId = isIdentifierFeature(h, prof?.unique || 0, totalRows);
      return !isId && ["target", "label", "outcome", "class", "disease", "readmit", "status", "churn", "diagnosis", "admit"].some((term) => lower.includes(term));
    });

    const defaultTarget = targetCandidates.length > 0 ? targetCandidates[0] : headers[headers.length - 1];
    
    analysisTargetSelect.innerHTML = headers
      .map((h) => {
        const isRec = targetCandidates.includes(h) ? " (Recommended)" : "";
        const isSel = h === defaultTarget ? " selected" : "";
        return `<option value="${escapeAttribute(h)}"${isSel}>${escapeHtml(h)}${isRec}</option>`;
      })
      .join("");
    if (runAnalysisBtn) runAnalysisBtn.disabled = false;

    // Create candidate features with unified identifier detection
    const fallbackFeatures = headers.map((h) => {
      const prof = activeDataset.profiles?.find((p) => p.name === h);
      const isNum = prof ? prof.type === "numeric" : false;
      const uniqueCount = prof?.unique || 0;
      const isId = isIdentifierFeature(h, uniqueCount, totalRows);

      const dataType = isId ? "Identifier" : (isNum ? "Numeric" : "Categorical");
      return {
        name: h,
        column: h,
        data_type: dataType,
        type: dataType,
        is_recommended: !isId,
        is_identifier: isId,
        unique_values: uniqueCount,
      };
    });
    populateFeatureSelector(fallbackFeatures, defaultTarget);
  } else {
    analysisTargetSelect.innerHTML = `<option value="">(Select a target feature)</option>`;
    if (runAnalysisBtn) runAnalysisBtn.disabled = true;
    populateFeatureSelector([], "");
  }
}

async function runFeatureAnalysis() {
  const target = analysisTargetSelect ? analysisTargetSelect.value : "";
  if (!target) {
    alert("Please select a target feature to analyze.");
    return;
  }

  const selectedFeaturesArr = Array.from(selectedPredictorFeatures).filter((f) => f !== target);
  if (selectedFeaturesArr.length === 0) {
    alert("Please select at least one predictor feature (X) to analyze.");
    return;
  }

  const origBtnHtml = runAnalysisBtn.innerHTML;
  runAnalysisBtn.disabled = true;
  runAnalysisBtn.innerHTML = `<span>⏳</span><span>Analyzing...</span>`;

  try {
    const res = await fetch(apiUrl("/api/feature-analysis"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: activeFilename,
        target_column: target,
        selected_features: selectedFeaturesArr,
        features: selectedFeaturesArr,
      }),
    });

    const data = await res.json();
    if (!res.ok || data.status === "error") {
      throw new Error(data.message || "Failed to compute feature analysis.");
    }

    featureAnalysisData = data;

    if (data.candidate_features && data.candidate_features.length) {
      candidateFeaturesList = data.candidate_features;
    }

    if (activeAnalysisSubtab === "overview") {
      switchAnalysisSubtab("distribution");
    } else {
      switchAnalysisSubtab(activeAnalysisSubtab);
    }
  } catch (err) {
    alert(`Feature analysis error: ${err.message}`);
  } finally {
    runAnalysisBtn.disabled = false;
    runAnalysisBtn.innerHTML = origBtnHtml;
  }
}

function renderDistributionTab(data) {
  if (!distFeatureSelect || !distStage) return;
  const numFeats = Object.keys(data.distribution_comparison?.numerical || {});
  const catFeats = Object.keys(data.distribution_comparison?.categorical || {});
  const allFeats = [...numFeats, ...catFeats];

  if (!allFeats.length) {
    distStage.innerHTML = `<div class="empty-state">No distribution features available for this dataset.</div>`;
    return;
  }

  const currentVal = distFeatureSelect.value;
  distFeatureSelect.innerHTML = allFeats.map((feat) => {
    const isNum = numFeats.includes(feat);
    const label = `${feat} (${isNum ? "Violin / Continuous" : "Grouped / Categorical"})`;
    const sel = (feat === currentVal || (!currentVal && feat === allFeats[0])) ? " selected" : "";
    return `<option value="${escapeAttribute(feat)}"${sel}>${escapeHtml(label)}</option>`;
  }).join("");

  const chosenFeat = distFeatureSelect.value || allFeats[0];
  renderSelectedDistribution(data, chosenFeat);
}

function renderSelectedDistribution(data, featName) {
  if (!distStage) return;
  const numDist = data.distribution_comparison?.numerical?.[featName];
  const catDist = data.distribution_comparison?.categorical?.[featName];

  if (numDist) {
    const targetClasses = Object.keys(numDist);
    if (!targetClasses.length) {
      distStage.innerHTML = `<div class="empty-state">No numerical distribution data for feature ${escapeHtml(featName)}.</div>`;
      return;
    }

    let globalMin = Infinity;
    let globalMax = -Infinity;
    targetClasses.forEach((cls) => {
      const info = numDist[cls];
      if (info.min < globalMin) globalMin = info.min;
      if (info.max > globalMax) globalMax = info.max;
      if (info.kde && info.kde.length) {
        info.kde.forEach((pt) => {
          if (pt.x < globalMin) globalMin = pt.x;
          if (pt.x > globalMax) globalMax = pt.x;
        });
      }
    });
    if (globalMin === Infinity) { globalMin = 0; globalMax = 1; }
    if (globalMin === globalMax) { globalMax += 1; }

    const colors = [
      { fill: "rgba(13, 124, 102, 0.25)", stroke: "#0d7c66", box: "#095748" },
      { fill: "rgba(225, 112, 85, 0.25)", stroke: "#e17055", box: "#d63031" },
      { fill: "rgba(9, 132, 227, 0.25)", stroke: "#0984e3", box: "#0c2461" },
      { fill: "rgba(108, 92, 231, 0.25)", stroke: "#6c5ce7", box: "#4834d4" },
    ];

    let cardsHtml = "";
    targetClasses.forEach((cls, idx) => {
      const info = numDist[cls];
      const color = colors[idx % colors.length];
      const svg = generateViolinSvg(info, globalMin, globalMax, color);
      cardsHtml += `
        <div class="violin-card">
          <h4>${escapeHtml(data.target_column)} = <strong>${escapeHtml(cls)}</strong> (${info.count} samples)</h4>
          <div class="violin-svg-wrap">
            ${svg}
          </div>
          <div class="violin-stats-summary">
            <span><strong>Mean:</strong> ${formatNumber(info.mean)}</span>
            <span><strong>Std:</strong> ${formatNumber(info.std)}</span>
            <span><strong>Median:</strong> ${formatNumber(info.median)}</span>
            <span><strong>IQR:</strong> ${formatNumber(info.q75 - info.q25)}</span>
          </div>
        </div>
      `;
    });

    distStage.innerHTML = `
      <div style="margin-bottom: 8px;">
        <strong>Numerical Feature:</strong> <code>${escapeHtml(featName)}</code> stratified across target <code>${escapeHtml(data.target_column)}</code>
      </div>
      <div class="violin-plots-container">
        ${cardsHtml}
      </div>
    `;
  } else if (catDist) {
    const categories = Object.keys(catDist);
    let rowsHtml = "";
    const colors = ["#0d7c66", "#e17055", "#0984e3", "#6c5ce7", "#fdcb6e"];

    categories.forEach((catVal) => {
      const breakdown = catDist[catVal];
      const targetKeys = Object.keys(breakdown);
      let barSegments = "";
      targetKeys.forEach((tgtKey, i) => {
        const pct = breakdown[tgtKey] || 0;
        if (pct > 0) {
          barSegments += `
            <div class="cat-dist-segment" style="width: ${pct}%; background-color: ${colors[i % colors.length]};" title="${data.target_column}=${tgtKey}: ${pct}%">
              ${pct >= 12 ? `${pct}%` : ""}
            </div>
          `;
        }
      });

      rowsHtml += `
        <div class="cat-dist-row">
          <div class="cat-dist-label" title="${escapeAttribute(catVal)}">${escapeHtml(catVal)}</div>
          <div class="cat-dist-stacked-bar">${barSegments}</div>
          <div style="font-size: 0.78rem; color: #64748b; text-align: right;">
            ${targetKeys.map((k, i) => `<span style="color: ${colors[i % colors.length]}; font-weight: 700;">${k}: ${breakdown[k]}%</span>`).join(" ")}
          </div>
        </div>
      `;
    });

    distStage.innerHTML = `
      <div style="margin-bottom: 8px;">
        <strong>Categorical Feature:</strong> <code>${escapeHtml(featName)}</code> proportions across target <code>${escapeHtml(data.target_column)}</code>
      </div>
      <div class="cat-dist-container">
        ${rowsHtml}
      </div>
    `;
  }
}

function generateViolinSvg(info, globalMin, globalMax, color) {
  const width = 340;
  const height = 280;
  const padTop = 20;
  const padBottom = 30;
  const padLeft = 60;
  const padRight = 30;
  const plotH = height - padTop - padBottom;
  const centerX = padLeft + (width - padLeft - padRight) / 2;
  const maxViolinHalfWidth = (width - padLeft - padRight) / 2 - 10;

  const getY = (val) => padTop + (1 - (val - globalMin) / (globalMax - globalMin || 1)) * plotH;

  let pathPoints = "";
  const kde = info.kde || [];
  if (kde.length > 1) {
    const leftPoints = kde.map((pt) => {
      const y = getY(pt.x);
      const x = centerX - (pt.density * maxViolinHalfWidth);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const rightPoints = [...kde].reverse().map((pt) => {
      const y = getY(pt.x);
      const x = centerX + (pt.density * maxViolinHalfWidth);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    pathPoints = `M ${leftPoints.join(" L ")} L ${rightPoints.join(" L ")} Z`;
  }

  const minY = getY(info.min);
  const maxY = getY(info.max);
  const q25Y = getY(info.q25);
  const q75Y = getY(info.q75);
  const medY = getY(info.median);

  const ticks = [globalMin, (globalMin + globalMax) / 2, globalMax];
  const tickLines = ticks.map((t) => {
    const y = getY(t);
    return `
      <line x1="${padLeft - 5}" y1="${y}" x2="${width - padRight}" y2="${y}" stroke="#f1f5f9" stroke-dasharray="2,2" />
      <text x="${padLeft - 8}" y="${y + 4}" font-size="10" fill="#94a3b8" text-anchor="end">${formatNumber(t)}</text>
    `;
  }).join("");

  return `
    <svg viewBox="0 0 ${width} ${height}" class="violin-svg" style="width: 100%; height: 100%;">
      <!-- Background grid ticks -->
      ${tickLines}
      <!-- Axis line -->
      <line x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${height - padBottom}" stroke="#cbd5e1" stroke-width="1.5" />
      
      <!-- Violin KDE Body -->
      ${pathPoints ? `<path d="${pathPoints}" fill="${color.fill}" stroke="${color.stroke}" stroke-width="2" />` : ""}

      <!-- Mini Box Plot in Center -->
      <!-- Whisker line -->
      <line x1="${centerX}" y1="${minY}" x2="${centerX}" y2="${maxY}" stroke="${color.box}" stroke-width="2" />
      <!-- Whisker caps -->
      <line x1="${centerX - 6}" y1="${minY}" x2="${centerX + 6}" y2="${minY}" stroke="${color.box}" stroke-width="2" />
      <line x1="${centerX - 6}" y1="${maxY}" x2="${centerX + 6}" y2="${maxY}" stroke="${color.box}" stroke-width="2" />
      <!-- IQR Box -->
      <rect x="${centerX - 8}" y="${Math.min(q25Y, q75Y)}" width="16" height="${Math.max(Math.abs(q25Y - q75Y), 2)}" fill="${color.box}" rx="2" />
      <!-- Median line / circle -->
      <circle cx="${centerX}" cy="${medY}" r="3.5" fill="#ffffff" stroke="${color.box}" stroke-width="1.5" />
    </svg>
  `;
}

function renderCorrelationTab(data) {
  if (!heatmapStage || !corrRankingsStage) return;
  const corrData = data.correlation_analysis;
  if (!corrData || !corrData.features || !corrData.features.length) {
    heatmapStage.innerHTML = `<div class="empty-state">No numerical features available for correlation analysis.</div>`;
    corrRankingsStage.innerHTML = `<div class="empty-state">No numerical correlations available.</div>`;
    return;
  }

  const feats = corrData.features;
  const matrix = corrData.matrix;

  let tableHtml = `<table class="heatmap-table"><thead><tr><th class="heatmap-corner"></th>`;
  feats.forEach((f) => {
    tableHtml += `<th title="${escapeAttribute(f)}" class="heatmap-col-header"><span>${escapeHtml(f)}</span></th>`;
  });
  tableHtml += `</tr></thead><tbody>`;

  feats.forEach((rowFeat) => {
    tableHtml += `<tr><th title="${escapeAttribute(rowFeat)}" class="heatmap-row-header">${escapeHtml(rowFeat)}</th>`;
    feats.forEach((colFeat) => {
      const val = matrix[rowFeat]?.[colFeat] ?? 0;
      const color = getHeatmapColor(val);
      const textColor = Math.abs(val) > 0.45 ? "#ffffff" : "#1e293b";
      const relationText = rowFeat === colFeat
        ? "Perfect correlation with self"
        : `${Math.abs(val) >= 0.7 ? "Strong" : Math.abs(val) >= 0.3 ? "Moderate" : "Weak"} ${val >= 0 ? "positive" : "negative"} correlation`;
      const tooltip = `${rowFeat} × ${colFeat}\nPearson r = ${val >= 0 ? "+" : ""}${val.toFixed(3)}\n(${relationText})`;

      tableHtml += `
        <td class="heatmap-cell" style="background-color: ${color}; color: ${textColor};" title="${escapeAttribute(tooltip)}" data-row="${escapeAttribute(rowFeat)}" data-col="${escapeAttribute(colFeat)}">
          ${val.toFixed(2)}
        </td>
      `;
    });
    tableHtml += `</tr>`;
  });
  const totalSelected = data.total_features || (data.selected_features?.length) || feats.length;
  const catFeats = data.categorical_features || [];
  let noteHtml = "";
  if (catFeats.length > 0) {
    noteHtml = `
      <div style="font-size: 0.78rem; color: #64748b; margin-bottom: 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 6px 12px; display: flex; align-items: center; gap: 6px;">
        <span style="font-weight: 700; color: #0f172a;">📊 Showing ${feats.length} Numeric Features:</span>
        <span>Pearson correlation ($r$) evaluates continuous numerical relationships. ${catFeats.length} categorical attribute${catFeats.length > 1 ? "s" : ""} (${catFeats.slice(0, 3).join(", ")}${catFeats.length > 3 ? "..." : ""}) are evaluated in <strong>Mutual Information</strong> & <strong>Single-Feature Models</strong>.</span>
      </div>
    `;
  }

  tableHtml += `</tbody></table>`;
  heatmapStage.innerHTML = noteHtml + tableHtml;

  const targetCorrs = corrData.target_correlations || [];
  if (!targetCorrs.length) {
    corrRankingsStage.innerHTML = `<div class="empty-state">No direct correlations with target.</div>`;
    return;
  }

  let ranksHtml = "";
  targetCorrs.forEach((item) => {
    const r = item.pearson;
    const isPos = r >= 0;
    const absPct = Math.min(Math.abs(r) * 100, 100);
    ranksHtml += `
      <div class="corr-rank-row">
        <div class="corr-rank-feature" title="${escapeAttribute(item.feature)}">${escapeHtml(item.feature)}</div>
        <div class="corr-bar-track">
          <div class="corr-bar-fill ${isPos ? "is-positive" : "is-negative"}" style="width: ${absPct.toFixed(1)}%;"></div>
        </div>
        <div class="corr-val-tag" style="color: ${isPos ? "#059669" : "#dc2626"};">${r > 0 ? "+" : ""}${r.toFixed(3)}</div>
      </div>
    `;
  });
  corrRankingsStage.innerHTML = ranksHtml;
}

function getHeatmapColor(val) {
  if (val >= 0) {
    const intensity = Math.min(val, 1);
    const r = 255;
    const g = Math.round(255 - intensity * (255 - 38));
    const b = Math.round(255 - intensity * (255 - 38));
    return `rgb(${r}, ${g}, ${b})`;
  } else {
    const intensity = Math.min(Math.abs(val), 1);
    const r = Math.round(255 - intensity * (255 - 37));
    const g = Math.round(255 - intensity * (255 - 99));
    const b = 255;
    return `rgb(${r}, ${g}, ${b})`;
  }
}

function renderMutualInfoTab(data) {
  if (!miStage) return;
  const miData = data.mutual_information;
  if (!miData || !miData.rankings || !miData.rankings.length) {
    miStage.innerHTML = `<div class="empty-state">No mutual information rankings available.</div>`;
    return;
  }

  if (miTargetBadge) {
    miTargetBadge.textContent = `Target: ${data.target_column} (${data.task_type || "Classification"})`;
  }

  const rankings = miData.rankings;
  const maxScore = Math.max(...rankings.map((r) => r.mutual_info_score), 0.001);

  let html = "";
  rankings.forEach((item, idx) => {
    const pct = Math.min((item.mutual_info_score / maxScore) * 100, 100);
    const featType = item.type || item.data_type || "Categorical";
    const typeClass = featType === "Numeric" ? "type-pill-numeric" : "type-pill-cat";

    html += `
      <div class="mi-rank-row">
        <div class="mi-feature-identity">
          <span class="mi-rank-num">#${idx + 1}</span>
          <strong class="mi-feat-name" title="${escapeAttribute(item.feature)}">${escapeHtml(item.feature)}</strong>
          <span class="type-pill ${typeClass}">${escapeHtml(featType)}</span>
        </div>
        <div class="mi-bar-container">
          <div class="mi-bar-fill" style="width: ${pct.toFixed(1)}%;"></div>
        </div>
        <div class="mi-score-val" title="Raw Mutual Information Score: ${item.mutual_info_score.toFixed(4)}">
          ${item.mutual_info_score.toFixed(4)}
        </div>
      </div>
    `;
  });
  miStage.innerHTML = html;
}

function renderSingleModelsTab(data) {
  if (!singleModelTableStage || !singleModelChartStage) return;
  const singleData = data.single_feature_predictions;
  if (!singleData || !singleData.features || !singleData.features.length) {
    singleModelTableStage.innerHTML = `<div class="empty-state">No single-feature models trained.</div>`;
    singleModelChartStage.innerHTML = `<div class="empty-state">No model chart data.</div>`;
    return;
  }

  const isClassif = (data.task_type || "").includes("classification");
  const metricCol1 = isClassif ? "CV Accuracy" : "R² Score";
  const metricCol2 = isClassif ? "ROC-AUC (Weighted)" : "MAE";
  const metricCol3 = isClassif ? "F1-Score" : "RMSE";
  const baselineText = typeof singleData.baseline_score === "number" ? `Baseline (${singleData.baseline_metric_name || "Majority"}): ${(singleData.baseline_score * 100).toFixed(1)}%` : "";

  let tableHtml = `
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
      <span class="text-xs text-muted"><strong>${escapeHtml(baselineText)}</strong></span>
    </div>
    <table class="model-leaderboard-table">
      <thead>
        <tr>
          <th>Rank</th>
          <th>Feature</th>
          <th>Model</th>
          <th>${metricCol1}</th>
          <th>${metricCol2}</th>
          <th>${metricCol3}</th>
          <th>
            Rating
            <button type="button" class="rating-info-btn" id="ratingInfoTriggerBtn" title="Click to see how ratings and metrics are calculated">ℹ️</button>
          </th>
        </tr>
      </thead>
      <tbody>
  `;

  singleData.features.forEach((m, idx) => {
    const val1 = isClassif ? m.metrics?.cv_accuracy : m.metrics?.cv_r2;
    const val2 = isClassif ? m.metrics?.roc_auc : m.metrics?.cv_mae;
    const val3 = isClassif ? m.metrics?.f1_score : m.metrics?.cv_rmse;

    const ratingBadge = m.rating_badge || ((val1 >= 0.75 || (!isClassif && val1 >= 0.5)) ? "metric-badge-high" : (val1 >= 0.6 || (!isClassif && val1 >= 0.2)) ? "metric-badge-med" : "metric-badge-low");
    const statusPill = m.rating || ((val1 >= 0.75 || (!isClassif && val1 >= 0.5)) ? "Strong" : (val1 >= 0.6 || (!isClassif && val1 >= 0.2)) ? "Moderate" : "Weak");
    const explanation = m.rating_explanation || `Performance score: ${typeof val1 === "number" ? val1.toFixed(3) : "-"}`;

    tableHtml += `
      <tr>
        <td><strong>#${idx + 1}</strong></td>
        <td><strong title="${escapeAttribute(m.feature)}">${escapeHtml(m.feature)}</strong></td>
        <td><span class="type-pill" style="font-size: 0.72rem;">${escapeHtml(m.model_type)}</span></td>
        <td><span class="${ratingBadge}">${typeof val1 === "number" ? val1.toFixed(3) : "-"}</span></td>
        <td>${typeof val2 === "number" ? val2.toFixed(3) : "-"}</td>
        <td>${typeof val3 === "number" ? val3.toFixed(3) : "-"}</td>
        <td><span class="${ratingBadge}" title="${escapeAttribute(explanation)}" style="cursor: help;">${statusPill}</span></td>
      </tr>
    `;
  });
  tableHtml += `</tbody></table>`;
  singleModelTableStage.innerHTML = tableHtml;

  // Attach rating info trigger
  const triggerBtn = document.querySelector("#ratingInfoTriggerBtn");
  if (triggerBtn) {
    triggerBtn.addEventListener("click", () => {
      ratingInfoModal?.classList.remove("is-hidden");
    });
  }

  const top5 = singleData.features.slice(0, 6);
  let chartHtml = `<div style="display: flex; flex-direction: column; gap: 10px; padding: 6px;">`;
  top5.forEach((m) => {
    const val1 = isClassif ? m.metrics?.cv_accuracy : m.metrics?.cv_r2;
    const pct = isClassif ? (val1 || 0) * 100 : Math.max((val1 || 0) * 100, 0);
    chartHtml += `
      <div style="display: grid; grid-template-columns: 110px 1fr 50px; align-items: center; gap: 8px; font-size: 0.8rem;">
        <span title="${escapeAttribute(m.feature)}" style="font-weight: 700; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">${escapeHtml(m.feature)}</span>
        <div style="background: #f1f5f9; height: 14px; border-radius: 7px; overflow: hidden;">
          <div style="width: ${pct.toFixed(1)}%; height: 100%; background: linear-gradient(90deg, #6366f1, #4f46e5); border-radius: 7px;"></div>
        </div>
        <span style="font-weight: 800; color: #4338ca; text-align: right;">${typeof val1 === "number" ? val1.toFixed(3) : "-"}</span>
      </div>
    `;
  });
  chartHtml += `</div>`;
  singleModelChartStage.innerHTML = chartHtml;
}

function renderIntegratedTab(data) {
  if (!integratedSummaryStage) return;
  const intData = data.integrated_results;
  if (!intData || !intData.composite_rankings || !intData.composite_rankings.length) {
    integratedSummaryStage.innerHTML = `<div class="empty-state">No integrated scorecard available.</div>`;
    return;
  }

  const topDrivers = intData.top_drivers || [];
  let cardsHtml = `<div class="top-drivers-cards">`;
  topDrivers.forEach((driver, i) => {
    cardsHtml += `
      <div class="top-driver-card">
        <span>🏆 Rank #${i + 1} Top Predictor</span>
        <strong>${escapeHtml(driver.feature)}</strong>
        <div style="display: flex; gap: 6px; align-items: center; margin-top: 4px;">
          <span class="metric-badge-high" style="font-size: 0.75rem;">Score: ${driver.composite_score.toFixed(1)} / 100</span>
          <span class="type-pill" style="font-size: 0.7rem;">${driver.type}</span>
        </div>
      </div>
    `;
  });
  cardsHtml += `</div>`;

  let tableHtml = `
    <div class="table-wrap" style="margin-top: 14px;">
      <table class="model-leaderboard-table">
        <thead>
          <tr>
            <th>Rank</th>
            <th>Feature</th>
            <th>Type</th>
            <th>Correlation Score</th>
            <th>Mutual Info Score</th>
            <th>Predictive Score</th>
            <th>Composite Score</th>
            <th>Importance</th>
          </tr>
        </thead>
        <tbody>
  `;

  intData.composite_rankings.forEach((item) => {
    const rankClass = item.rank === 1 ? "rank-1" : item.rank === 2 ? "rank-2" : item.rank === 3 ? "rank-3" : "";
    const badgeClass = item.is_identifier ? "metric-badge-id" : (item.composite_score >= 60 ? "metric-badge-high" : item.composite_score >= 35 ? "metric-badge-med" : "metric-badge-low");
    const idNotice = item.is_identifier ? ` <span class="id-warning-badge" title="High-cardinality or record identifier (risk of data leakage)">⚠️ ID</span>` : "";

    const miDisplay = typeof item.mutual_info_score === "number"
      ? (item.mutual_info_score < 1.0 ? item.mutual_info_score.toFixed(4) : item.mutual_info_score.toFixed(1))
      : (item.mutual_info_score ?? "-");

    const corrDisplay = typeof item.correlation_score === "number"
      ? (item.correlation_score < 1.0 ? item.correlation_score.toFixed(4) : item.correlation_score.toFixed(1))
      : (item.correlation_score ?? "-");

    const predDisplay = typeof item.model_predictive_score === "number"
      ? item.model_predictive_score.toFixed(1)
      : (item.model_predictive_score ?? "-");

    tableHtml += `
      <tr>
        <td><span class="scorecard-rank-badge ${rankClass}">${item.rank}</span></td>
        <td><strong title="${escapeAttribute(item.feature)}">${escapeHtml(item.feature)}${idNotice}</strong></td>
        <td><span class="type-pill" style="font-size: 0.72rem;">${item.type}</span></td>
        <td>${corrDisplay}</td>
        <td>${miDisplay}</td>
        <td>${predDisplay}</td>
        <td>
          <div style="display: flex; flex-direction: column; gap: 2px;">
            <strong style="color: #0d7c66;">${item.composite_score.toFixed(1)}</strong>
            <div class="score-progress-bar">
              <div class="score-progress-fill" style="width: ${Math.min(item.composite_score, 100)}%;"></div>
            </div>
          </div>
        </td>
        <td><span class="${badgeClass}">${escapeHtml(item.driver_category)}</span></td>
      </tr>
    `;
  });
  tableHtml += `</tbody></table></div>`;

  integratedSummaryStage.innerHTML = cardsHtml + tableHtml;
}

// Initialize target list if dataset is already active
if (activeFilename) {
  loadCandidateTargets(activeFilename);
}

async function handleVectorDbStatusAction() {
  try {
    const res = await fetch(apiUrl("/api/vector-db/status"));
    const data = await res.json();
    if (!res.ok || data.status !== "success") {
      throw new Error(data.message || "Failed to load vector DB status");
    }
    let chunkRows = "";
    if (data.sample_chunks && data.sample_chunks.length) {
      chunkRows = data.sample_chunks.map((c, i) => `
        <div style="border-bottom: 1px solid var(--border); padding: 8px 0;">
          <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--muted); margin-bottom: 2px;">
            <span>Chunk #${i + 1} (${escapeHtml(c.metadata?.source_id || c.id)})</span>
            <span>Stage: ${escapeHtml(c.metadata?.stage || "pipeline")}</span>
          </div>
          <div style="font-size: 0.8rem; color: var(--text); line-height: 1.4;">${escapeHtml(c.text ? c.text.slice(0, 180) : "")}${c.text && c.text.length > 180 ? "..." : ""}</div>
        </div>
      `).join("");
    } else {
      chunkRows = '<div class="empty-state">No chunks currently indexed. Upload files or re-index to populate embeddings.</div>';
    }

    workflowOutput.innerHTML = `
      <strong>Vector Database & Knowledge Plane</strong>
      <div class="workflow-notification">
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 12px;">
          <div style="background: var(--surface); padding: 10px; border-radius: 6px; border: 1px solid var(--border);">
            <span style="font-size: 0.72rem; color: var(--muted); display: block;">Vector Backend</span>
            <strong style="color: var(--accent); font-size: 0.95rem;">${escapeHtml(data.backend)}</strong>
          </div>
          <div style="background: var(--surface); padding: 10px; border-radius: 6px; border: 1px solid var(--border);">
            <span style="font-size: 0.72rem; color: var(--muted); display: block;">Total Embeddings</span>
            <strong style="font-size: 0.95rem;">${Number(data.total_embeddings || 0).toLocaleString()} vectors</strong>
          </div>
          <div style="background: var(--surface); padding: 10px; border-radius: 6px; border: 1px solid var(--border);">
            <span style="font-size: 0.72rem; color: var(--muted); display: block;">Embedding Model</span>
            <strong style="font-size: 0.82rem;">${escapeHtml(data.model)} (${data.embedding_dim}-dim)</strong>
          </div>
          <div style="background: var(--surface); padding: 10px; border-radius: 6px; border: 1px solid var(--border);">
            <span style="font-size: 0.72rem; color: var(--muted); display: block;">Metric & Index Type</span>
            <strong style="font-size: 0.82rem;">${escapeHtml(data.distance_metric)} / ${escapeHtml(data.index_type)}</strong>
          </div>
        </div>
        <h4 style="margin: 12px 0 6px 0; font-size: 0.85rem;">Indexed Chunks Preview:</h4>
        <div style="max-height: 250px; overflow-y: auto; background: var(--bg); padding: 8px 12px; border-radius: 6px; border: 1px solid var(--border);">
          ${chunkRows}
        </div>
      </div>
    `;
    updateStudioResult({
      title: "Vector DB Status",
      message: `${data.backend} active with ${Number(data.total_embeddings || 0).toLocaleString()} vectors.`,
    });
  } catch (err) {
    workflowOutput.innerHTML = `<div class="workflow-notification" style="color: var(--danger);">Error loading Vector DB status: ${escapeHtml(err.message)}</div>`;
  }
}

function renderVectorDbSearchTester() {
  workflowOutput.innerHTML = `
    <strong>Test Semantic Similarity Search (ANN)</strong>
    <div class="workflow-notification">
      <p style="font-size: 0.82rem; color: var(--muted); margin-bottom: 8px;">Run real-time vector queries against high-dimensional embeddings using Cosine Distance (<=>) in <strong>pgvector</strong> or ChromaDB.</p>
      <div style="margin-bottom: 8px;">
        <label style="font-size: 0.78rem; font-weight: 600; display: block; margin-bottom: 4px;">Search Query Text:</label>
        <input type="text" id="vectorSearchQueryInput" value="patient diagnosis and readmission factors" placeholder="Enter semantic query phrase..." style="width: 100%; padding: 6px 10px; border-radius: 4px; border: 1px solid var(--border); font-size: 0.85rem;" />
      </div>
      <div style="display: flex; gap: 12px; align-items: flex-end; margin-bottom: 12px;">
        <div>
          <label style="font-size: 0.74rem; color: var(--muted); display: block;">Top-K:</label>
          <select id="vectorSearchTopK" class="db-engine-select" style="padding: 4px 8px; font-size: 0.8rem;">
            <option value="3">3</option>
            <option value="5" selected>5</option>
            <option value="10">10</option>
          </select>
        </div>
        <div style="flex: 1;">
          <label style="font-size: 0.74rem; color: var(--muted); display: flex; justify-content: space-between;">
            <span>Min Similarity Threshold:</span>
            <span id="vectorSearchThresholdLabel" style="font-weight: 600;">0.00</span>
          </label>
          <input type="range" id="vectorSearchThresholdSlider" min="0.0" max="0.95" step="0.05" value="0.0" style="width: 100%;" />
        </div>
        <button type="button" class="sub-action-button" id="executeVectorSearchTestBtn" style="white-space: nowrap; margin-bottom: 0;">⚡ Run ANN Search</button>
      </div>
      <div id="vectorSearchResultsArea" style="min-height: 80px; max-height: 280px; overflow-y: auto; background: var(--bg); padding: 8px; border-radius: 6px; border: 1px solid var(--border);">
        <div class="empty-state">Click "Run ANN Search" to retrieve ranked vector matches.</div>
      </div>
    </div>
  `;

  const slider = document.getElementById("vectorSearchThresholdSlider");
  const sliderLabel = document.getElementById("vectorSearchThresholdLabel");
  if (slider && sliderLabel) {
    slider.addEventListener("input", (e) => {
      sliderLabel.textContent = Number(e.target.value).toFixed(2);
    });
  }

  const runBtn = document.getElementById("executeVectorSearchTestBtn");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const qInput = document.getElementById("vectorSearchQueryInput");
      const topKSelect = document.getElementById("vectorSearchTopK");
      const resultsArea = document.getElementById("vectorSearchResultsArea");
      const query = qInput ? qInput.value.trim() : "";
      if (!query) {
        if (resultsArea) resultsArea.innerHTML = '<div class="empty-state" style="color: var(--danger);">Please enter a search query phrase.</div>';
        return;
      }
      if (resultsArea) resultsArea.innerHTML = '<div class="empty-state">Querying vector index with embedding model...</div>';
      try {
        const threshold = slider ? parseFloat(slider.value) : 0.0;
        const topK = topKSelect ? parseInt(topKSelect.value, 10) : 5;
        const res = await fetch(apiUrl("/api/vector-db/search-test"), {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query, limit: topK, threshold }),
        });
        const data = await res.json();
        if (!res.ok || data.status !== "success") {
          throw new Error(data.message || "Vector search failed");
        }
        if (!data.matches || !data.matches.length) {
          resultsArea.innerHTML = `<div class="empty-state">No chunks matched threshold &ge; ${(threshold * 100).toFixed(0)}%. Try lowering the threshold or changing query terms.</div>`;
          return;
        }
        resultsArea.innerHTML = data.matches.map((m, idx) => {
          const scorePct = ((m.vector_score || 0) * 100).toFixed(1);
          const badgeClass = m.vector_score >= 0.75 ? "color: #16a34a;" : (m.vector_score >= 0.5 ? "color: #d97706;" : "color: #64748b;");
          return `
            <div style="border-bottom: 1px solid var(--border); padding: 8px 0;">
              <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-weight: 600; font-size: 0.8rem;">#${idx + 1} Source: ${escapeHtml(m.metadata?.source_id || m.id)}</span>
                <span style="font-size: 0.78rem; font-weight: 700; ${badgeClass}">Match Score: ${scorePct}%</span>
              </div>
              <div style="font-size: 0.8rem; color: var(--text); line-height: 1.4;">${escapeHtml(m.text || "")}</div>
            </div>
          `;
        }).join("");
      } catch (err) {
        if (resultsArea) resultsArea.innerHTML = `<div class="empty-state" style="color: var(--danger);">Search test failed: ${escapeHtml(err.message)}</div>`;
      }
    });
  }

  updateStudioResult({
    title: "ANN Vector Search Tester",
    message: "Ready to test semantic queries.",
  });
}

async function handleVectorDbReindexAction() {
  workflowOutput.innerHTML = `
    <strong>Re-indexing Vector Database</strong>
    <div class="workflow-notification">Starting incremental document chunking and vector embedding generation...</div>
  `;
  updateStudioResult({
    title: "Re-indexing Vector DB",
    message: "Generating embeddings...",
  });
  try {
    const res = await fetch(apiUrl("/api/index-documents"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: true }),
    });
    const data = await res.json();
    workflowOutput.innerHTML = `
      <strong>Vector Database Re-index Completed</strong>
      <div class="workflow-notification">
        <p>✓ Successfully triggered indexing. Document chunks are being stored in the active vector database.</p>
        <span style="font-size: 0.78rem; color: var(--muted);">${escapeHtml(data.message || JSON.stringify(data))}</span>
      </div>
    `;
    updateStudioResult({
      title: "Re-index Triggered",
      message: "Vector embeddings updated.",
    });
    refreshIndexStatus();
  } catch (err) {
    workflowOutput.innerHTML = `<div class="workflow-notification" style="color: var(--danger);">Re-index failed: ${escapeHtml(err.message)}</div>`;
  }
}

async function handleVectorDbPurgeAction() {
  if (!confirm("Are you sure you want to purge all stored vector embeddings from the vector database?")) {
    return;
  }
  workflowOutput.innerHTML = `
    <strong>Purging Vector Database</strong>
    <div class="workflow-notification">Clearing all vector embeddings and resetting index...</div>
  `;
  try {
    const res = await fetch(apiUrl("/api/vector-db/purge"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    });
    const data = await res.json();
    if (!res.ok || data.status !== "success") {
      throw new Error(data.message || "Purge failed");
    }
    workflowOutput.innerHTML = `
      <strong>Vector Database Purged</strong>
      <div class="workflow-notification">
        <p>✓ All vector embeddings have been cleared from the database.</p>
      </div>
    `;
    updateStudioResult({
      title: "Vector DB Purged",
      message: "Index cleared.",
    });
    refreshIndexStatus();
  } catch (err) {
    workflowOutput.innerHTML = `<div class="workflow-notification" style="color: var(--danger);">Purge failed: ${escapeHtml(err.message)}</div>`;
  }
}



function renderProvenance(provenance) {
  if (!provenance) return "";
  const definitionCards = (provenance.metadata || []).map((entry) => {
    const metadata = entry.definitions || {};
    const fields = Object.entries(metadata.columns || {}).map(([name, definition]) => {
      const meanings = [definition.description, definition.unit && `Unit: ${definition.unit}`,
        definition.aliases?.length && `Also called: ${definition.aliases.join(", ")}`,
        definition.missing_values?.length && `Missing: ${definition.missing_values.join(", ")}`,
        definition.role && `Role: ${definition.role}`,
        ...Object.entries(definition.outcome_codes || {}).map(([code, meaning]) => `${code}: ${meaning}`)].filter(Boolean);
      return `<li><strong>${escapeHtml(name)}</strong>: ${escapeHtml(meanings.join(" · "))}</li>`;
    }).join("");
    return `<section><strong>${escapeHtml(entry.file)} · metadata revision ${escapeHtml(String(entry.revision))}</strong>
      ${metadata.description ? `<p>${escapeHtml(metadata.description)}</p>` : ""}
      ${metadata.grain ? `<p>One row represents: ${escapeHtml(metadata.grain)}</p>` : ""}
      ${fields ? `<ul>${fields}</ul>` : ""}
      ${entry.text_layers?.length ? `<p>Documentation: ${escapeHtml(entry.text_layers.join(", "))}</p>` : ""}</section>`;
  }).join("");
  const joins = (provenance.relationships || []).map((relation) => {
    const counts = relation.verification || {};
    return `<p><strong>Join:</strong> ${escapeHtml(relation.source_file)} (${escapeHtml(relation.source_key)}) → ${escapeHtml(relation.target_file)} (${escapeHtml(relation.target_key)})
      · ${escapeHtml((relation.cardinality || "").replaceAll("_", " "))}<br>
      Across the full files, before question filters: unmatched rows ${escapeHtml(String(counts.source_unmatched_rows ?? 0))} in the first file, ${escapeHtml(String(counts.target_unmatched_rows ?? 0))} in the second.
      Missing keys excluded: ${escapeHtml(String(counts.source_missing_keys ?? 0))} and ${escapeHtml(String(counts.target_missing_keys ?? 0))}.</p>`;
  }).join("");
  const grain = typeof provenance.counting_grain === "string" ? `<p>Counting grain: ${escapeHtml(provenance.counting_grain)}</p>` : "";
  const grouped = (provenance.preaggregations || []).map((item) => `<p>Before joining, ${escapeHtml(item.file)} was grouped by ${escapeHtml(item.group_by)}: ${escapeHtml((item.metrics || []).map((metric) => `${metric.function}(${metric.column}) → ${metric.alias}`).join(", "))}.</p>`).join("");
  return `<details class="answer-provenance"><summary>How this answer was grounded${provenance.partial ? " · Partial evidence" : ""}</summary>
    <p><strong>Files used:</strong> ${escapeHtml((provenance.files_used || []).join(", "))}</p>${grain}${definitionCards}${grouped}${joins}
    ${provenance.missing_evidence?.length ? `<p>Missing evidence: ${escapeHtml(provenance.missing_evidence.join(", "))}</p>` : ""}</details>`;
}

const metadataDialog = document.querySelector("#datasetMetadataDialog");
const metadataSourceSelect = document.querySelector("#metadataSource");
let loadedMetadata = null;
function metadataNames() {
  return [...new Set([...uploadedSources.map((source) => source.backendName || source.name), activeWorkflowDataset || activeFilename].filter(Boolean))];
}
function metadataOptions(values, selected = "", empty = false) {
  return `${empty ? '<option value="">Not set</option>' : ""}` + values.map((value) => `<option value="${escapeAttribute(value)}" ${value === selected ? "selected" : ""}>${escapeHtml(value)}</option>`).join("");
}
async function loadDatasetMetadata() {
  const status = document.querySelector("#metadataEditorStatus");
  status.textContent = "Loading definitions…";
  try {
    const response = await fetch(apiUrl(`/api/dataset-metadata?file=${encodeURIComponent(metadataSourceSelect.value)}`));
    const entry = await response.json();
    if (!response.ok) throw new Error(entry.message || "Unable to load metadata");
    loadedMetadata = entry;
    const metadata = entry.metadata || {};
    document.querySelector("#metadataDescription").value = metadata.description || "";
    document.querySelector("#metadataGrain").value = metadata.grain || "";
    document.querySelector("#metadataColumnFields").innerHTML = `<h3>Column definitions</h3>` + entry.schema.columns.map((name) => {
      const definition = metadata.columns?.[name] || {};
      return `<fieldset class="metadata-column" data-column="${escapeAttribute(name)}"><legend>${escapeHtml(name)} · ${escapeHtml(entry.schema.column_types[name] || "text")}</legend>
        <label>Meaning <input data-field="description" value="${escapeAttribute(definition.description || "")}"></label>
        <label>Aliases, comma separated <input data-field="aliases" value="${escapeAttribute((definition.aliases || []).join(", "))}"></label>
        <label>Unit <input data-field="unit" value="${escapeAttribute(definition.unit || "")}"></label>
        <label>Missing markers, comma separated <input data-field="missing_values" value="${escapeAttribute((definition.missing_values || []).join(", "))}"></label>
        <label>Role <select data-field="role">${metadataOptions(["", "identifier", "feature", "target", "timestamp"], definition.role || "")}</select></label>
        <label>Outcome codes as JSON, e.g. {&quot;EARLY&quot;:&quot;early&quot;,&quot;N&quot;:&quot;no&quot;} <input data-field="outcome_codes" value="${escapeAttribute(JSON.stringify(definition.outcome_codes || {}))}"></label>
      </fieldset>`;
    }).join("");
    document.querySelector("#metadataEntityKey").innerHTML = metadataOptions(entry.schema.columns, metadata.entity_key, true);
    document.querySelector("#metadataTimeKey").innerHTML = metadataOptions(entry.schema.columns, metadata.time_key, true);
    document.querySelector("#metadataTemporalRule").value = metadata.temporal_rule || "";
    document.querySelector("#metadataRelationships").innerHTML = "";
    (metadata.relationships || []).forEach(addMetadataRelationship);
    status.textContent = entry.stale ? "Source changed. Review these definitions and reconfirm relationships before saving." : `Revision ${entry.revision}. Changes are checked against the actual source data.`;
  } catch (error) {loadedMetadata = null; status.textContent = error.message;}
}
function addMetadataRelationship(relation = {}) {
  if (!loadedMetadata) return;
  const row = document.createElement("fieldset"); row.className = "metadata-relation";
  row.innerHTML = `<legend>Verified key relationship</legend>
    <label>Target file <select data-rel="target_file">${metadataOptions([...new Set([...metadataNames().filter((name) => name !== loadedMetadata.filename), relation.target_file].filter(Boolean))], relation.target_file, true)}</select></label>
    <label>This file key <select data-rel="source_key">${metadataOptions(loadedMetadata.schema.columns, relation.source_key, true)}</select></label>
    <label>Target key <select data-rel="target_key"><option value="">Choose target first</option></select></label>
    <label>Cardinality <select data-rel="cardinality">${metadataOptions(["many_to_one", "one_to_one", "one_to_many"], relation.cardinality || "many_to_one")}</select></label>
    <label><input data-rel="confirmed" type="checkbox" ${relation.confirmed && !relation.stale && !loadedMetadata.stale ? "checked" : ""}> I confirm these keys and this relationship</label>
    <button type="button" class="metadata-remove-relation">Remove relationship</button>`;
  const target = row.querySelector('[data-rel="target_file"]');
  const refreshKeys = async () => {
    if (!target.value) return;
    try {
      const response = await fetch(apiUrl(`/api/dataset-metadata?file=${encodeURIComponent(target.value)}`));
      const entry = await response.json();
      if (!response.ok) throw new Error(entry.message);
      row.querySelector('[data-rel="target_key"]').innerHTML = metadataOptions(entry.schema.columns, relation.target_key, true);
    } catch(error) {document.querySelector("#metadataEditorStatus").textContent = error.message;}
  };
  target.addEventListener("change", () => {row.querySelector('[data-rel="confirmed"]').checked = false; refreshKeys();});
  row.querySelector(".metadata-remove-relation").addEventListener("click", () => row.remove());
  document.querySelector("#metadataRelationships").appendChild(row);
  refreshKeys();
}
document.querySelector("#manageMetadataButton")?.addEventListener("click", () => {
  metadataSourceSelect.innerHTML = metadataOptions(metadataNames(), activeWorkflowDataset || activeFilename);
  metadataDialog.showModal(); loadDatasetMetadata();
});
document.querySelector("#metadataClose")?.addEventListener("click", () => metadataDialog.close());
metadataSourceSelect?.addEventListener("change", loadDatasetMetadata);
document.querySelector("#metadataAddRelationship")?.addEventListener("click", () => addMetadataRelationship());
document.querySelector("#datasetMetadataForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  const status = document.querySelector("#metadataEditorStatus");
  if (!loadedMetadata) return;
  const button = event.target.querySelector('button[type="submit"]'); button.disabled = true;
  try {
    const columns = {};
    document.querySelectorAll(".metadata-column").forEach((element) => {
      const definition = {};
      element.querySelectorAll("[data-field]").forEach((input) => {
        if (!input.value.trim()) return;
        const field = input.dataset.field;
        const value = field === "aliases" || field === "missing_values" ? input.value.split(",").map((text) => text.trim()).filter(Boolean) : field === "outcome_codes" ? JSON.parse(input.value) : input.value.trim();
        if (field === "outcome_codes" && !Object.keys(value).length) return;
        definition[field] = value;
      });
      if (Object.keys(definition).length) columns[element.dataset.column] = definition;
    });
    const relationships = [...document.querySelectorAll(".metadata-relation")].map((element) => Object.fromEntries([...element.querySelectorAll("[data-rel]")].map((input) => [input.dataset.rel, input.type === "checkbox" ? input.checked : input.value])));
    const metadata = {description:document.querySelector("#metadataDescription").value,grain:document.querySelector("#metadataGrain").value,columns,relationships,
      entity_key:document.querySelector("#metadataEntityKey").value,time_key:document.querySelector("#metadataTimeKey").value,temporal_rule:document.querySelector("#metadataTemporalRule").value};
    const response = await fetch(apiUrl("/api/dataset-metadata"), {method:"PUT",headers:{"Content-Type":"application/json"},body:JSON.stringify({filename:loadedMetadata.filename,revision:loadedMetadata.revision,source_checksum:loadedMetadata.source_checksum,metadata})});
    const entry = await response.json();
    if (!response.ok) throw new Error(entry.message || "Metadata could not be saved");
    loadedMetadata = entry;
    status.textContent = `Metadata revision ${entry.revision} saved. Confirmed relationships passed validation.`;
  } catch(error) {status.textContent = error.message;} finally {button.disabled = false;}
});
