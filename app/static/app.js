const API_BASE = "/api/v1";
const STORAGE_KEY = "ai-platform-api-key";

const state = {
  apiKey: "",
  view: "chat",
  conversations: [],
  activeConversationId: null,
  documents: [],
  models: [],
  evaluations: [],
  sending: false,
};

const $ = (id) => document.getElementById(id);

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function h(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function toast(message, kind = "info") {
  const node = h("div", `toast toast--${kind}`, message);
  $("toasts").append(node);
  window.setTimeout(() => node.remove(), 4800);
}

function handleError(error) {
  if (error instanceof ApiError && error.status === 401) {
    toast("Clé d'API manquante ou invalide. Renseignez-la en haut à droite.", "error");
    $("api-key").focus();
    return;
  }
  toast(error.message || "Une erreur est survenue.", "error");
}

async function api(path, { method = "GET", body, form } = {}) {
  const headers = {};
  if (state.apiKey) headers["X-API-Key"] = state.apiKey;

  let payload;
  if (form) {
    payload = form;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }

  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { method, headers, body: payload });
  } catch {
    throw new ApiError("API injoignable. Vérifiez que le serveur est démarré.", 0);
  }

  if (response.status === 204) return null;

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail =
      data && typeof data.detail === "string" ? data.detail : `Erreur ${response.status}`;
    throw new ApiError(detail, response.status);
  }

  return data;
}

const dateFormatter = new Intl.DateTimeFormat("fr-FR", {
  dateStyle: "short",
  timeStyle: "short",
});

function fmtDate(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : dateFormatter.format(date);
}

function fmtNumber(value) {
  return Number(value || 0).toLocaleString("fr-FR");
}

function fmtPct(value) {
  return `${(Number(value || 0) * 100).toFixed(1)} %`;
}

function fmtMs(value) {
  return `${Number(value || 0).toFixed(1)} ms`;
}

/* ------------------------------------------------------------------ */
/* Santé & navigation                                                  */
/* ------------------------------------------------------------------ */

async function checkHealth() {
  const pill = $("health-pill");
  pill.textContent = "Connexion…";
  pill.className = "pill pill--muted";
  try {
    const health = await api("/health");
    pill.textContent = `${health.environment} · v${health.version}`;
    pill.className = "pill pill--ok";
    pill.title = `${health.app} — ${health.environment}`;
  } catch {
    pill.textContent = "Hors ligne";
    pill.className = "pill pill--danger";
  }
}

function switchView(view) {
  const panel = document.querySelector(`[data-panel="${view}"]`);
  if (!panel) return;

  state.view = view;
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.classList.toggle("is-active", button.dataset.view === view);
  });
  document.querySelectorAll("[data-panel]").forEach((section) => {
    section.classList.toggle("is-active", section.dataset.panel === view);
  });

  window.history.replaceState(null, "", `#${view}`);
  refreshCurrentView();
}

function refreshCurrentView() {
  if (state.view === "chat") loadConversations();
  if (state.view === "documents") loadDocuments();
  if (state.view === "models") loadModels();
  if (state.view === "evaluations") loadEvaluations();
}

/* ------------------------------------------------------------------ */
/* Conversations & chat                                                */
/* ------------------------------------------------------------------ */

async function loadConversations() {
  try {
    const data = await api("/conversations?limit=50");
    state.conversations = data.items;
    renderConversations();
  } catch (error) {
    handleError(error);
  }
}

function renderConversations() {
  const list = $("conversation-list");
  clear(list);

  state.conversations.forEach((conversation) => {
    const item = h("li");
    const button = h(
      "button",
      `conversation${conversation.id === state.activeConversationId ? " is-active" : ""}`,
    );
    button.type = "button";
    button.append(h("span", "conversation__title", conversation.title));
    button.append(
      h(
        "span",
        "conversation__meta",
        `${conversation.message_count} message(s) · ${fmtDate(conversation.updated_at)}`,
      ),
    );
    button.addEventListener("click", () => openConversation(conversation.id));
    item.append(button);
    list.append(item);
  });

  $("conversation-empty").hidden = state.conversations.length > 0;
}

function renderWelcome() {
  const messages = $("messages");
  clear(messages);

  const welcome = h("div", "welcome");
  welcome.append(h("h3", null, "Assistant documentaire"));
  welcome.append(
    h(
      "p",
      null,
      "Les réponses sont construites à partir des passages retrouvés dans votre base documentaire, avec des citations vérifiables.",
    ),
  );

  const suggestions = h("div", "suggestions");
  [
    "Quels sont les avantages du RAG ?",
    "Comment fonctionne la recherche TF-IDF ?",
    "Quelles métriques servent à évaluer un modèle ?",
  ].forEach((question) => {
    const button = h("button", "suggestion", question);
    button.type = "button";
    button.dataset.question = question;
    suggestions.append(button);
  });
  welcome.append(suggestions);
  messages.append(welcome);
}

function newConversation() {
  state.activeConversationId = null;
  $("chat-title").textContent = "Nouvelle conversation";
  $("chat-subtitle").textContent = "Posez une question sur les documents indexés.";
  $("delete-conversation").hidden = true;
  renderWelcome();
  renderConversations();
  $("chat-input").focus();
}

async function openConversation(conversationId) {
  try {
    const detail = await api(`/conversations/${conversationId}`);
    state.activeConversationId = detail.id;
    $("chat-title").textContent = detail.title;
    $("chat-subtitle").textContent =
      `${detail.message_count} message(s) · mise à jour ${fmtDate(detail.updated_at)}`;
    $("delete-conversation").hidden = false;

    const messages = $("messages");
    clear(messages);
    if (!detail.messages.length) {
      renderWelcome();
    } else {
      detail.messages.forEach((message) => messages.append(renderMessage(message)));
    }
    renderConversations();
    scrollMessages();
  } catch (error) {
    handleError(error);
  }
}

function renderMessage(message) {
  const wrap = h("article", `msg msg--${message.role}`);

  const meta = h("div", "msg__meta");
  meta.append(h("span", null, message.role === "user" ? "Vous" : "Assistant"));
  meta.append(h("span", null, fmtDate(message.created_at)));
  wrap.append(meta);

  wrap.append(h("p", "msg__content", message.content));

  if (message.latency_ms !== null && message.latency_ms !== undefined) {
    wrap.append(h("span", "msg__latency", `Généré en ${fmtMs(message.latency_ms)}`));
  }

  if (Array.isArray(message.citations) && message.citations.length) {
    const list = h("ol", "citations");
    message.citations.forEach((citation) => {
      const item = h("li");
      item.append(h("strong", null, `[${citation.index}] ${citation.document_title}`));
      item.append(h("span", "citations__score", `pertinence ${Number(citation.score).toFixed(3)}`));
      item.append(h("p", null, citation.excerpt));
      list.append(item);
    });
    wrap.append(list);
  }

  return wrap;
}

function scrollMessages() {
  const messages = $("messages");
  messages.scrollTop = messages.scrollHeight;
}

function appendTyping() {
  removeTyping();
  const typing = h("div", "typing");
  typing.id = "typing";
  typing.append(h("span"), h("span"), h("span"), h("em", null, "Recherche dans les documents…"));
  $("messages").append(typing);
  scrollMessages();
}

function removeTyping() {
  $("typing")?.remove();
}

async function sendChat(event) {
  event.preventDefault();
  if (state.sending) return;

  const input = $("chat-input");
  const message = input.value.trim();
  if (!message) return;

  state.sending = true;
  const sendButton = $("chat-send");
  sendButton.disabled = true;
  appendTyping();

  try {
    const response = await api("/chat", {
      method: "POST",
      body: {
        message,
        conversation_id: state.activeConversationId,
        max_citations: 3,
      },
    });
    input.value = "";
    state.activeConversationId = response.conversation_id;
    await openConversation(response.conversation_id);
    await loadConversations();
  } catch (error) {
    removeTyping();
    handleError(error);
  } finally {
    state.sending = false;
    sendButton.disabled = false;
    input.focus();
  }
}

async function deleteActiveConversation() {
  if (!state.activeConversationId) return;
  if (!window.confirm("Supprimer cette conversation et tous ses messages ?")) return;

  try {
    await api(`/conversations/${state.activeConversationId}`, { method: "DELETE" });
    newConversation();
    await loadConversations();
    toast("Conversation supprimée.", "success");
  } catch (error) {
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Recherche                                                           */
/* ------------------------------------------------------------------ */

async function runSearch(event) {
  event.preventDefault();
  const query = $("search-query").value.trim();
  if (!query) return;

  const topK = Number($("search-top-k").value) || 5;
  const container = $("search-results");
  clear(container);
  container.append(h("p", "empty", "Recherche en cours…"));

  try {
    const data = await api("/rag/search", {
      method: "POST",
      body: { query, top_k: topK },
    });
    clear(container);

    if (!data.results.length) {
      container.append(h("p", "empty", "Aucun passage pertinent. Essayez d'autres termes."));
      return;
    }

    data.results.forEach((result) => {
      const card = h("div", "result-card");
      const head = h("div", "result-card__head");
      head.append(h("strong", null, result.document_title));
      head.append(
        h("span", "muted", `passage ${result.chunk_index + 1} · score ${result.score.toFixed(3)}`),
      );
      card.append(head);

      const bar = h("div", "scorebar");
      const fill = h("span");
      fill.style.width = `${Math.min(100, Math.max(2, result.score * 100))}%`;
      bar.append(fill);
      card.append(bar);
      card.append(h("p", null, result.content));
      container.append(card);
    });

    container.append(
      h("p", "muted", `${data.total} résultat(s) en ${fmtMs(data.latency_ms)}`),
    );
  } catch (error) {
    clear(container);
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Documents                                                           */
/* ------------------------------------------------------------------ */

async function loadDocuments() {
  try {
    const [documents, stats] = await Promise.all([
      api("/documents?limit=100"),
      api("/rag/stats"),
    ]);
    state.documents = documents.items;
    $("document-stats").textContent =
      `${stats.documents_indexed} document(s) · ${stats.chunks_indexed} passage(s)`;
    renderDocuments();
  } catch (error) {
    handleError(error);
  }
}

function renderDocuments() {
  const body = $("document-rows");
  clear(body);

  state.documents.forEach((document) => {
    const row = h("tr");
    const title = h("td", "title-cell", document.title);
    title.title = document.title;
    row.append(title);
    row.append(h("td", null, fmtNumber(document.chunk_count)));
    row.append(h("td", null, fmtNumber(document.char_count)));
    row.append(h("td", null, fmtDate(document.created_at)));

    const actions = h("td", "actions");
    const remove = h("button", "btn btn--danger btn--small", "Supprimer");
    remove.type = "button";
    remove.addEventListener("click", () => deleteDocument(document));
    actions.append(remove);
    row.append(actions);

    body.append(row);
  });

  $("document-empty").hidden = state.documents.length > 0;
}

async function addDocument(event) {
  event.preventDefault();
  const title = $("document-title").value.trim();
  const content = $("document-content").value.trim();
  if (!title || !content) return;

  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    await api("/documents/text", { method: "POST", body: { title, content } });
    event.target.reset();
    toast("Document indexé.", "success");
    await loadDocuments();
  } catch (error) {
    handleError(error);
  } finally {
    button.disabled = false;
  }
}

async function uploadDocument(event) {
  event.preventDefault();
  const fileInput = $("document-file");
  const file = fileInput.files[0];
  if (!file) return;

  const form = new FormData();
  form.append("file", file);
  const title = $("document-upload-title").value.trim();
  if (title) form.append("title", title);

  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  try {
    await api("/documents", { method: "POST", form });
    event.target.reset();
    toast("Fichier téléversé et indexé.", "success");
    await loadDocuments();
  } catch (error) {
    handleError(error);
  } finally {
    button.disabled = false;
  }
}

async function deleteDocument(document) {
  if (!window.confirm(`Supprimer « ${document.title} » et ses passages ?`)) return;
  try {
    await api(`/documents/${document.id}`, { method: "DELETE" });
    toast("Document supprimé.", "success");
    await loadDocuments();
  } catch (error) {
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Modèles                                                             */
/* ------------------------------------------------------------------ */

async function loadModels() {
  try {
    const data = await api("/models?limit=100");
    state.models = data.items;
    renderModels();
    populateModelSelects();
  } catch (error) {
    handleError(error);
  }
}

function statusBadge(status) {
  const labels = { active: "actif", registered: "enregistré", archived: "archivé" };
  const classes = { active: "pill--ok", registered: "pill--warn", archived: "pill--muted" };
  return h("span", `pill ${classes[status] || "pill--muted"}`, labels[status] || status);
}

function renderModels() {
  const body = $("model-rows");
  clear(body);

  state.models.forEach((model) => {
    const row = h("tr");
    row.append(h("td", null, model.name));
    row.append(h("td", null, model.version));

    const status = h("td");
    status.append(statusBadge(model.status));
    row.append(status);

    row.append(h("td", null, `${model.task} · ${model.provider}`));
    row.append(h("td", null, model.is_loaded ? "oui" : "non"));

    const actions = h("td", "actions");
    if (model.status !== "active") {
      const activate = h("button", "btn btn--small", "Activer");
      activate.type = "button";
      activate.addEventListener("click", () => activateModel(model));
      actions.append(activate);
    }
    if (model.is_loaded) {
      const unload = h("button", "btn btn--ghost btn--small", "Décharger");
      unload.type = "button";
      unload.addEventListener("click", () => unloadModel(model));
      actions.append(unload);
    }
    row.append(actions);

    body.append(row);
  });

  $("model-empty").hidden = state.models.length > 0;
}

function populateModelSelects() {
  ["inference-model", "evaluation-model"].forEach((id) => {
    const select = $(id);
    const previous = select.value;
    clear(select);

    state.models.forEach((model) => {
      const suffix = model.status === "active" ? " (actif)" : "";
      const option = h("option", null, `${model.name} · ${model.version}${suffix}`);
      option.value = model.name;
      select.append(option);
    });

    if (!state.models.length) {
      const option = h("option", null, "Aucun modèle disponible");
      option.value = "";
      select.append(option);
    }

    if (previous && state.models.some((model) => model.name === previous)) {
      select.value = previous;
    }
  });
}

async function activateModel(model) {
  try {
    await api(`/models/${model.id}/activate`, { method: "POST" });
    toast(`${model.name} ${model.version} activé.`, "success");
    await loadModels();
  } catch (error) {
    handleError(error);
  }
}

async function unloadModel(model) {
  try {
    await api(`/models/${model.id}/unload`, { method: "POST" });
    toast(`${model.name} ${model.version} déchargé.`, "success");
    await loadModels();
  } catch (error) {
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Inférence                                                           */
/* ------------------------------------------------------------------ */

async function runInference(event) {
  event.preventDefault();
  const model = $("inference-model").value;
  if (!model) {
    toast("Aucun modèle disponible pour l'inférence.", "error");
    return;
  }

  const inputs = $("inference-inputs")
    .value.split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  if (!inputs.length) {
    toast("Ajoutez au moins un texte à analyser.", "error");
    return;
  }

  const body = { model, inputs };
  const version = $("inference-version").value.trim();
  if (version) body.version = version;

  const container = $("inference-result");
  clear(container);
  container.append(h("p", "empty", "Inférence en cours…"));

  try {
    const data = await api("/inference/predict", { method: "POST", body });
    clear(container);

    const summary = h("div", "result-card");
    const head = h("div", "result-card__head");
    head.append(h("strong", null, `${data.model.name} · ${data.model.version}`));
    head.append(
      h("span", "muted", `${data.batch_size} texte(s) · ${fmtMs(data.latency_ms)}`),
    );
    summary.append(head);
    container.append(summary);

    data.predictions.forEach((prediction, index) => {
      const card = h("div", "result-card");
      const cardHead = h("div", "result-card__head");
      cardHead.append(h("strong", null, inputs[index]));
      cardHead.append(h("span", "pill pill--ok", prediction.label));
      card.append(cardHead);

      const bar = h("div", "scorebar");
      const fill = h("span");
      fill.style.width = `${Math.max(2, prediction.score * 100)}%`;
      bar.append(fill);
      card.append(bar);
      card.append(h("p", "muted", `Confiance : ${fmtPct(prediction.score)}`));
      container.append(card);
    });
  } catch (error) {
    clear(container);
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Évaluations                                                         */
/* ------------------------------------------------------------------ */

async function loadEvaluations() {
  try {
    const data = await api("/evaluations?limit=20");
    state.evaluations = data.items;
    renderEvaluationHistory();
  } catch (error) {
    handleError(error);
  }
}

function renderEvaluation(run) {
  const container = $("evaluation-result");
  clear(container);

  const metrics = h("div", "metrics");
  [
    ["Exactitude", fmtPct(run.metrics.accuracy)],
    ["Précision macro", fmtPct(run.metrics.precision_macro)],
    ["Rappel macro", fmtPct(run.metrics.recall_macro)],
    ["F1 macro", fmtPct(run.metrics.f1_macro)],
    ["Latence moyenne", fmtMs(run.metrics.latency_avg_ms)],
    ["Débit", `${Math.round(run.metrics.throughput_per_second)}/s`],
  ].forEach(([label, value]) => {
    const metric = h("div", "metric");
    metric.append(h("span", null, label));
    metric.append(h("strong", null, value));
    metrics.append(metric);
  });
  container.append(metrics);

  const detail = h("div", "result-card");
  const head = h("div", "result-card__head");
  head.append(h("strong", null, `${run.model.name} · ${run.model.version}`));
  head.append(
    h("span", "muted", `${run.dataset_name} · ${run.samples_count} échantillons`),
  );
  detail.append(head);

  const tableWrap = h("div", "table-wrap");
  const table = h("table", "table");
  const thead = h("thead");
  const headRow = h("tr");
  ["Classe", "Précision", "Rappel", "F1", "Support"].forEach((label) => {
    headRow.append(h("th", null, label));
  });
  thead.append(headRow);
  table.append(thead);

  const tbody = h("tbody");
  Object.entries(run.metrics.per_class).forEach(([label, values]) => {
    const row = h("tr");
    row.append(h("td", null, label));
    row.append(h("td", null, fmtPct(values.precision)));
    row.append(h("td", null, fmtPct(values.recall)));
    row.append(h("td", null, fmtPct(values.f1_score)));
    row.append(h("td", null, fmtNumber(values.support)));
    tbody.append(row);
  });
  table.append(tbody);
  tableWrap.append(table);
  detail.append(tableWrap);
  container.append(detail);
}

function renderEvaluationHistory() {
  const container = $("evaluation-history");
  clear(container);

  if (!state.evaluations.length) {
    container.append(h("p", "empty", "Aucune évaluation enregistrée."));
    return;
  }

  state.evaluations.forEach((run) => {
    const item = h("div", "history-item");
    const main = h("div", "history-item__main");
    main.append(h("strong", null, `${run.model.name} · ${run.model.version}`));
    main.append(
      h(
        "span",
        null,
        `${run.dataset_name} · ${fmtDate(run.created_at)} · exactitude ${fmtPct(run.metrics.accuracy)} · F1 ${fmtPct(run.metrics.f1_macro)}`,
      ),
    );
    item.append(main);

    const actions = h("div", "row");
    const view = h("button", "btn btn--ghost btn--small", "Détails");
    view.type = "button";
    view.addEventListener("click", () => {
      renderEvaluation(run);
      $("evaluation-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
    actions.append(view);

    const remove = h("button", "btn btn--danger btn--small", "Supprimer");
    remove.type = "button";
    remove.addEventListener("click", () => deleteEvaluation(run));
    actions.append(remove);
    item.append(actions);

    container.append(item);
  });
}

async function runEvaluation(event) {
  event.preventDefault();
  const model = $("evaluation-model").value;
  if (!model) {
    toast("Aucun modèle disponible pour l'évaluation.", "error");
    return;
  }

  const dataset = $("evaluation-dataset").value;
  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  $("evaluation-result").replaceChildren(h("p", "empty", "Évaluation en cours…"));

  try {
    const run = await api("/evaluations", {
      method: "POST",
      body: { model, dataset },
    });
    renderEvaluation(run);
    toast(`Évaluation terminée : exactitude ${fmtPct(run.metrics.accuracy)}.`, "success");
    await loadEvaluations();
  } catch (error) {
    handleError(error);
  } finally {
    button.disabled = false;
  }
}

async function deleteEvaluation(run) {
  if (!window.confirm(`Supprimer l'évaluation du ${fmtDate(run.created_at)} ?`)) return;
  try {
    await api(`/evaluations/${run.id}`, { method: "DELETE" });
    toast("Évaluation supprimée.", "success");
    await loadEvaluations();
  } catch (error) {
    handleError(error);
  }
}

/* ------------------------------------------------------------------ */
/* Initialisation                                                      */
/* ------------------------------------------------------------------ */

function bindEvents() {
  document.querySelectorAll("[data-view]").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.view));
  });

  $("api-key").addEventListener("change", (event) => {
    state.apiKey = event.target.value.trim();
    try {
      if (state.apiKey) localStorage.setItem(STORAGE_KEY, state.apiKey);
      else localStorage.removeItem(STORAGE_KEY);
    } catch {
      /* stockage indisponible : la clé reste en mémoire */
    }
    checkHealth();
    refreshCurrentView();
  });

  $("new-conversation").addEventListener("click", newConversation);
  $("delete-conversation").addEventListener("click", deleteActiveConversation);
  $("chat-form").addEventListener("submit", sendChat);
  $("messages").addEventListener("click", (event) => {
    const suggestion = event.target.closest("[data-question]");
    if (!suggestion) return;
    $("chat-input").value = suggestion.dataset.question;
    $("chat-form").requestSubmit();
  });

  $("search-form").addEventListener("submit", runSearch);
  $("document-form").addEventListener("submit", addDocument);
  $("upload-form").addEventListener("submit", uploadDocument);
  $("inference-form").addEventListener("submit", runInference);
  $("evaluation-form").addEventListener("submit", runEvaluation);

  $("refresh-documents").addEventListener("click", loadDocuments);
  $("refresh-models").addEventListener("click", loadModels);
  $("refresh-evaluations").addEventListener("click", loadEvaluations);
}

async function init() {
  try {
    state.apiKey = localStorage.getItem(STORAGE_KEY) || "";
  } catch {
    state.apiKey = "";
  }
  $("api-key").value = state.apiKey;

  bindEvents();

  const hash = window.location.hash.replace("#", "");
  if (["chat", "search", "documents", "models", "inference", "evaluations"].includes(hash)) {
    switchView(hash);
  }

  await checkHealth();
  await Promise.allSettled([
    loadConversations(),
    loadDocuments(),
    loadModels(),
    loadEvaluations(),
  ]);
}

init();
