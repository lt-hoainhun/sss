const I18N = {
  vi: {
    brandSubtitle: "Gợi ý tin tức bằng Sentence Embeddings • Hồ sơ người dùng • Xử lý Cold-Start",
    benchmarkLink: "Bảng chỉ số đánh giá",
    searchPlaceholder: "Tìm kiếm tin tức theo ngữ nghĩa hoặc chủ đề (VD: 'trí tuệ nhân tạo', 'bóng đá', 'chứng khoán')...",
    clearBtn: "Xóa",
    searchBtn: "Tìm theo ngữ nghĩa",
    scopeLabel: "Phạm vi tìm:",
    scopeHybrid: "Toàn vẹn (Dataset + Live Web)",
    scopeLive: "Chỉ tìm Live Web (Tin mới thực tế)",
    scopeCatalog: "Chỉ trong Dataset",
    readSource: "Đọc bài gốc ↗",
    tryLabel: "Thử nhanh:",
    chip1: "AI & chip bán dẫn",
    chip2: "Lãi suất & chứng khoán",
    chip3: "Năng lượng mặt trời",
    chip4: "Bóng đá & thể thao",
    tabWarm: "User có sẵn",
    tabCold: "User mới",
    tabNewItem: "+ Bài mới",
    selectUserLabel: "Chọn hồ sơ người dùng",
    historyLabel: "Lịch sử đã đọc gần đây",
    coldDesc: "Giả lập <strong>người dùng mới hoàn toàn (Cold Start)</strong> chưa có lịch sử đọc. Chọn chủ đề quan tâm hoặc nhập mô tả sở thích để tạo gợi ý ngay.",
    coldTopicsLabel: "Chủ đề quan tâm ban đầu",
    coldPromptLabel: "Mô tả sở thích (không bắt buộc)",
    coldPlaceholder: "VD: chip bán dẫn, điện toán lượng tử, năng lượng sạch...",
    coldBtn: "Tạo danh sách gợi ý Cold-Start",
    newItemDesc: "Thử nghiệm <strong>Item Cold Start</strong>: thêm một bài báo hoàn toàn mới chưa từng có lượt click và đưa vào hệ thống tìm kiếm ngay lập tức.",
    newTitleLabel: "Tiêu đề bài báo",
    newCategoryLabel: "Chuyên mục",
    newAbstractLabel: "Tóm tắt nội dung",
    newAbstractPlaceholder: "Nhập tóm tắt ngắn gọn bằng tiếng Việt cho bài báo mới...",
    addItemBtn: "Thêm & Index bài báo mới",
    controlsTitle: "Điều chỉnh Mô hình & Xếp hạng",
    archLabel: "Mô hình gợi ý",
    modelMainSub: "Mô hình chính (Embeddings)",
    modelBaseSub: "Baseline (Từ khóa)",
    mmrLabel: "Cân bằng Liên quan / Đa dạng (MMR λ)",
    mmrLow: "0.30 Đa dạng cao",
    mmrHigh: "1.00 Thuần độ khớp",
    topKLabel: "Số bài hiển thị (Top-K)",
    defaultFeedTitle: "Gợi ý bài viết cá nhân hóa",
    defaultFeedSub: "Xếp hạng theo hồ sơ Transformer có trọng số thời gian + MMR",
    diversityLabel: "Độ đa dạng (ILD)",
    latencyLabel: "Thời gian phản hồi",
    benchTitle: "Kết quả đánh giá Offline (Baseline vs. Transformer + MMR)",
    benchDesc: "Các chỉ số đo trên tập Test gồm Precision@10, NDCG@10, Coverage@10 và Diversity@10.",
    matchLabel: "Độ khớp",
    emptyFeed: "Không tìm thấy bài viết phù hợp. Hãy thử từ khóa rộng hơn hoặc chọn chủ đề khác.",
    noHistory: "Chưa có lịch sử đọc.",
    recentCount: (n) => `${n} bài gần đây`,
    readsCount: (n) => `${n} bài đã đọc`,
    warmFeedTitle: (label) => `Gợi ý cá nhân hóa cho: ${label}`,
    warmFeedSub: "Tổng hợp từ lịch sử đọc có trọng số thời gian",
    coldFeedTitle: "Danh sách gợi ý cho User mới (Cold Start)",
    coldFeedSubPref: "Tạo từ chủ đề đã chọn + độ phổ biến + đa dạng hóa MMR",
    coldFeedSubZero: "Chưa chọn chủ đề: kết hợp bài phổ biến + đa dạng hóa MMR",
    searchFeedTitle: (q) => `Kết quả tìm kiếm cho "${q}"`,
    searchFeedSub: "Truy xuất trực tiếp giữa câu truy vấn và nội dung bài báo",
    benchPreviewPill: "Chế độ xem thử (Chưa chạy đánh giá)",
    benchVerifiedPill: "Đã kiểm chứng trên tập Test",
    benchPreviewNote: "Hãy chạy lần lượt <code>python scripts/run_prepare_data.py</code>, <code>python scripts/run_build_index.py</code> và <code>python scripts/run_evaluate.py</code> để sinh bảng số liệu Precision@k, NDCG@k, Coverage và Diversity thực tế tại đây.",
    benchWarmSec: "Người dùng có lịch sử (Warm Users — Test Split)",
    benchColdSec: "Người dùng mới (Cold-Start Users — Test Split)",
    benchModelCol: "Mô hình / Cấu hình",
    needTitleAbstract: "Vui lòng nhập đầy đủ tiêu đề và tóm tắt cho bài báo mới.",
    indexedMsg: (title, id) => `Đã thêm "${title}" (${id}). Bạn có thể thử tìm kiếm từ khóa trong tiêu đề ngay!`,
    openOriginalBtn: "Mở bài gốc trên Web ↗",
    markReadBtn: "+ Đánh dấu đã đọc & Cập nhật gợi ý",
    relatedArticlesTitle: "Bài viết liên quan tương tự (Semantic Neighbors)",
    loadingArticle: "Đang tải nội dung bài báo...",
    webFetchedNote: "Đã trích xuất thêm nội dung từ bài viết gốc:",
    markedReadMsg: (label) => `Đã thêm bài này vào lịch sử đọc của "${label}" và cập nhật lại gợi ý!`,
    searchingMsg: "Đang tìm kiếm trên kho dữ liệu & tin tức mới...",
  },
  en: {
    brandSubtitle: "Transformer Sentence Embeddings • User Profiles • Cold-Start Discovery",
    benchmarkLink: "Benchmark Metrics",
    searchPlaceholder: "Search news semantically (e.g., 'AI chips and semiconductor manufacturing' or 'climate solar breakthroughs')...",
    clearBtn: "Clear",
    searchBtn: "Semantic Search",
    scopeLabel: "Scope:",
    scopeHybrid: "Full (Dataset + Live Web)",
    scopeLive: "Live Web News Only",
    scopeCatalog: "Dataset Catalog Only",
    readSource: "Read source ↗",
    tryLabel: "Try:",
    chip1: "AI safety & reasoning",
    chip2: "Rates & inflation",
    chip3: "Solar & clean grid",
    chip4: "Sports analytics",
    tabWarm: "Warm User",
    tabCold: "Cold Start",
    tabNewItem: "+ New Item",
    selectUserLabel: "Select User Profile",
    historyLabel: "Recent Reading History",
    coldDesc: "Simulate a brand-new user with <strong>zero interaction history</strong>. Pick onboarding topics or describe interests to build a cold-start profile.",
    coldTopicsLabel: "Onboarding Topics",
    coldPromptLabel: "Optional Interest Prompt",
    coldPlaceholder: "e.g., semiconductor fabs, quantum computing, and clean energy...",
    coldBtn: "Generate Cold-Start Feed",
    newItemDesc: "Demonstrate <strong>Item Cold Start</strong>: add an unseen article and index its content vector immediately without historical clicks.",
    newTitleLabel: "Article Headline",
    newCategoryLabel: "Category",
    newAbstractLabel: "Abstract / Summary",
    newAbstractPlaceholder: "Concise summary of the new article...",
    addItemBtn: "Index & Make Discoverable",
    controlsTitle: "Model & Ranking Controls",
    archLabel: "Retrieval Architecture",
    modelMainSub: "Dense Embeddings",
    modelBaseSub: "Lexical Baseline",
    mmrLabel: "MMR Relevance vs. Diversity (λ)",
    mmrLow: "0.30 Diverse",
    mmrHigh: "1.00 Pure Relevance",
    topKLabel: "Results (Top-K)",
    defaultFeedTitle: "Personalized Recommendations",
    defaultFeedSub: "Ranked by recency-weighted Transformer profile + MMR re-ranking",
    diversityLabel: "Diversity (ILD)",
    latencyLabel: "Latency",
    benchTitle: "Offline Evaluation Snapshot (Baseline vs. Transformer + MMR)",
    benchDesc: "Metrics computed on the held-out MIND-small test split across Precision@10, NDCG@10, Catalog Coverage@10, and Intra-List Diversity@10.",
    matchLabel: "Match",
    emptyFeed: "No matching articles found. Try a broader query or select different onboarding topics.",
    noHistory: "No reading history available.",
    recentCount: (n) => `${n} recent`,
    readsCount: (n) => `${n} reads`,
    warmFeedTitle: (label) => `Personalized Feed for ${label}`,
    warmFeedSub: "Built from recency-weighted user profile",
    coldFeedTitle: "Cold-Start Discovery Feed",
    coldFeedSubPref: "Constructed from onboarding preferences + popularity prior + MMR",
    coldFeedSubZero: "Zero-signal fallback using popularity prior + MMR diversity",
    searchFeedTitle: (q) => `Search Results for "${q}"`,
    searchFeedSub: "Direct query-to-article semantic retrieval",
    benchPreviewPill: "Preview Mode (Not Yet Evaluated)",
    benchVerifiedPill: "MIND-small Test Split Verified",
    benchPreviewNote: "Run <code>python scripts/run_prepare_data.py</code>, <code>python scripts/run_build_index.py</code>, and <code>python scripts/run_evaluate.py</code> to populate real MIND-small Precision@k, NDCG@k, Coverage, and Diversity metrics here.",
    benchWarmSec: "Warm Users — Test Split",
    benchColdSec: "Cold-Start Users — Test Split",
    benchModelCol: "Model / Setting",
    needTitleAbstract: "Please provide both a headline and an abstract.",
    indexedMsg: (title, id) => `Indexed "${title}" (${id}). Try searching for keywords from its headline!`,
    openOriginalBtn: "Open Original Source ↗",
    markReadBtn: "+ Mark as Read & Update Feed",
    relatedArticlesTitle: "Related Articles (Semantic Neighbors)",
    loadingArticle: "Loading article details...",
    webFetchedNote: "Extracted paragraphs from original source:",
    markedReadMsg: (label) => `Added to "${label}" reading history and refreshed recommendations!`,
    searchingMsg: "Searching catalog & live web news...",
  },
};

const state = {
  lang: "vi",
  mode: "warm",
  modelType: "transformer",
  mmrLambda: 0.70,
  topK: 9,
  selectedUserId: null,
  selectedCategories: new Set(),
  users: [],
  categories: [],
  lastStatus: null,
};

const el = (id) => document.getElementById(id);
const t = () => I18N[state.lang];

const CATEGORY_CLASS_MAP = {
  "công nghệ": "cat-technology",
  "technology": "cat-technology",
  "tài chính": "cat-finance",
  "finance": "cat-finance",
  "thể thao": "cat-sports",
  "sports": "cat-sports",
  "khoa học": "cat-science",
  "science": "cat-science",
  "sức khỏe": "cat-health",
  "health": "cat-health",
  "thế giới": "cat-world",
  "world": "cat-world",
  "giải trí": "cat-entertainment",
  "entertainment": "cat-entertainment",
  "đời sống": "cat-lifestyle",
  "lifestyle": "cat-lifestyle",
};

function getCategoryClass(category) {
  const key = (category || "").toLowerCase().trim();
  return CATEGORY_CLASS_MAP[key] || "cat-world";
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text || "";
  return div.innerHTML;
}

function localizeReason(reason) {
  if (state.lang === "en" || !reason) return reason;
  if (reason.startsWith("Related to your read:")) {
    return reason.replace("Related to your read:", "Liên quan đến bài bạn đã đọc:");
  }
  if (reason.startsWith("Lexical TF-IDF similarity")) {
    return "Khớp từ khóa TF-IDF với lịch sử đọc";
  }
  if (reason.startsWith("TF-IDF keyword match")) {
    return "Khớp từ khóa TF-IDF";
  }
  if (reason.startsWith('Topic match [')) {
    return reason.replace('Topic match [', 'Khớp chủ đề [').replace('] for "', '] với "');
  }
  if (reason.startsWith('Live web news • Transformer match for "')) {
    return reason.replace('Live web news • Transformer match for "', 'Tin mới từ Web • Khớp Transformer với "');
  }
  if (reason.startsWith('Live web news • Ranked for "')) {
    return reason.replace('Live web news • Ranked for "', 'Tin mới từ Web • Xếp hạng theo "');
  }
  if (reason.startsWith('Semantic match for "')) {
    return reason.replace('Semantic match for "', 'Khớp ngữ nghĩa với "');
  }
  if (reason.startsWith("Cold-start diversified trending")) {
    return "Cold-start: Bài viết thịnh hành được đa dạng hóa chủ đề";
  }
  if (reason.startsWith("Cold-start match for selected topics")) {
    return reason.replace("Cold-start match for selected topics", "Cold-start: Phù hợp với chủ đề đã chọn");
  }
  if (reason.startsWith("Cold-start match for topics")) {
    return reason.replace("Cold-start match for topics", "Cold-start: Phù hợp chủ đề");
  }
  if (reason.startsWith("Cold-start match for")) {
    return reason.replace("Cold-start match for", "Cold-start: Khớp sở thích");
  }
  if (reason.startsWith("Popular item fallback")) {
    return "Gợi ý theo độ phổ biến (Baseline khi chưa có lịch sử)";
  }
  return reason;
}

function applyLanguage(lang) {
  state.lang = lang;
  const dict = I18N[lang];
  document.documentElement.lang = lang;

  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === lang);
  });

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.dataset.i18n;
    if (dict[key] !== undefined && typeof dict[key] === "string") {
      if (node.tagName === "P" && dict[key].includes("<strong>")) {
        node.innerHTML = dict[key];
      } else {
        node.textContent = dict[key];
      }
    }
  });

  el("search-input").placeholder = dict.searchPlaceholder;
  el("cold-query").placeholder = dict.coldPlaceholder;
  el("new-item-abstract").placeholder = dict.newAbstractPlaceholder;

  if (state.users.length) {
    populateUsers(state.users, true);
  }
  if (state.lastStatus) {
    renderBenchmark(state.lastStatus);
  }
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || "Request failed");
  }
  return resp.json();
}

function renderFeed(data, title, subtitle) {
  el("feed-title").textContent = title;
  el("feed-subtitle").textContent = `${subtitle} • ${data.model_used}`;
  el("telemetry-diversity").textContent = Number(data.intra_list_diversity || 0).toFixed(3);
  el("telemetry-latency").textContent = `${data.latency_ms} ms`;

  const grid = el("feed-grid");
  if (!data.items || data.items.length === 0) {
    grid.innerHTML = `<div class="empty-state">${escapeHtml(t().emptyFeed)}</div>`;
    return;
  }

  const maxScore = Math.max(...data.items.map((i) => Math.max(i.score, 0.001)), 0.001);

  grid.innerHTML = data.items
    .map((item) => {
      const catClass = getCategoryClass(item.category);
      const pct = Math.max(8, Math.min(100, Math.round((Math.max(item.score, 0) / maxScore) * 100)));
      const subcat = (item.subcategory || "").replace(/_/g, " ");
      const reasonDisplay = localizeReason(item.reason);
      const sourceHtml = item.url
        ? `<a class="source-link" href="${escapeHtml(item.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(t().readSource)}</a>`
        : "";
      return `
        <article class="article-card" data-news-id="${escapeHtml(item.news_id)}" data-reason="${escapeHtml(reasonDisplay)}">
          <div>
            <div class="card-meta">
              <span class="cat-badge ${catClass}">${escapeHtml(item.category)}</span>
              <span class="subcat-label">${escapeHtml(subcat)}</span>
            </div>
            <h3 class="card-title">${escapeHtml(item.title)}</h3>
            <p class="card-abstract">${escapeHtml(item.abstract)}</p>
          </div>
          <div class="card-footer">
            <div class="reason-pill">${escapeHtml(reasonDisplay)}</div>
            <div class="score-row">
              <span class="score-label">${escapeHtml(t().matchLabel)}</span>
              <div class="score-bar-track">
                <div class="score-bar-fill" style="width: ${pct}%"></div>
              </div>
              <span class="score-num">${Number(item.score).toFixed(3)}</span>
            </div>
            ${sourceHtml}
          </div>
        </article>
      `;
    })
    .join("");

  grid.querySelectorAll(".article-card").forEach((cardEl) => {
    cardEl.addEventListener("click", (e) => {
      if (e.target.closest("a.source-link")) return;
      openArticleModal(cardEl.dataset.newsId, cardEl.dataset.reason);
    });
  });
}

function renderHistory(historyItems) {
  const list = el("history-list");
  el("history-count").textContent = t().recentCount(historyItems.length);
  if (!historyItems || historyItems.length === 0) {
    list.innerHTML = `<div class="panel-desc">${escapeHtml(t().noHistory)}</div>`;
    return;
  }
  list.innerHTML = historyItems
    .map(
      (h) => `
      <div class="history-item" data-news-id="${escapeHtml(h.news_id)}">
        <div class="history-item-cat">${escapeHtml(h.category)}</div>
        <div class="history-item-title">${escapeHtml(h.title)}</div>
      </div>
    `
    )
    .join("");

  list.querySelectorAll(".history-item").forEach((itemEl) => {
    itemEl.addEventListener("click", () => {
      openArticleModal(itemEl.dataset.newsId, "");
    });
  });
}

function renderBenchmark(status) {
  const pill = el("benchmark-status-pill");
  const container = el("benchmark-content");

  if (!status.metrics_available || !status.metrics_summary || !status.metrics_summary.test_warm) {
    pill.textContent = t().benchPreviewPill;
    pill.className = "pill pill-neutral";
    container.innerHTML = `<p class="panel-desc">${t().benchPreviewNote}</p>`;
    return;
  }

  pill.textContent = t().benchVerifiedPill;
  pill.className = "pill pill-emerald";

  const sections = [
    { key: "test_warm", title: t().benchWarmSec },
    { key: "test_cold_start", title: t().benchColdSec },
  ];

  let html = "";
  for (const sec of sections) {
    const group = status.metrics_summary[sec.key];
    if (!group || Object.keys(group).length === 0) continue;

    html += `<h3 style="margin:14px 0 8px 0; font-size:0.95rem;">${escapeHtml(sec.title)}</h3>`;
    html += `
      <table class="metrics-table">
        <thead>
          <tr>
            <th>${escapeHtml(t().benchModelCol)}</th>
            <th>Precision@10</th>
            <th>NDCG@10</th>
            <th>Coverage@10</th>
            <th>Diversity@10</th>
          </tr>
        </thead>
        <tbody>
    `;
    for (const [modelName, m] of Object.entries(group)) {
      html += `
        <tr>
          <td><strong>${escapeHtml(modelName)}</strong></td>
          <td>${Number(m["Precision@10"] || 0).toFixed(4)}</td>
          <td>${Number(m["NDCG@10"] || 0).toFixed(4)}</td>
          <td>${Number(m["Coverage@10"] || 0).toFixed(4)}</td>
          <td>${Number(m["Diversity@10"] || 0).toFixed(4)}</td>
        </tr>
      `;
    }
    html += `</tbody></table>`;
  }
  container.innerHTML = html;
}

async function runWarmRecommendation() {
  if (!state.selectedUserId) return;
  const data = await apiFetch("/api/recommend", {
    method: "POST",
    body: JSON.stringify({
      user_id: state.selectedUserId,
      top_k: state.topK,
      model_type: state.modelType,
      mmr_lambda: state.mmrLambda,
    }),
  });
  renderHistory(data.history);
  const userObj = state.users.find((u) => u.user_id === state.selectedUserId);
  const label = userObj ? userObj.label : state.selectedUserId;
  renderFeed(data, t().warmFeedTitle(label), t().warmFeedSub);
}

async function runColdStart() {
  const categories = Array.from(state.selectedCategories);
  const query = el("cold-query").value.trim();
  const data = await apiFetch("/api/cold-start", {
    method: "POST",
    body: JSON.stringify({
      preferred_categories: categories,
      interest_query: query,
      top_k: state.topK,
      mmr_lambda: state.mmrLambda,
    }),
  });
  renderFeed(
    data,
    t().coldFeedTitle,
    categories.length || query ? t().coldFeedSubPref : t().coldFeedSubZero
  );
}

async function runSearch(queryText) {
  const q = (queryText ?? el("search-input").value).trim();
  if (!q) return;
  state.mode = "search";
  el("clear-search-btn").classList.remove("hidden");
  const scope = el("search-scope")?.value || "hybrid";
  el("feed-title").textContent = t().searchFeedTitle(q);
  el("feed-subtitle").textContent = t().searchingMsg;
  el("feed-grid").innerHTML = `<div class="empty-state">${escapeHtml(t().searchingMsg)}</div>`;
  try {
    const data = await apiFetch("/api/search", {
      method: "POST",
      body: JSON.stringify({
        query: q,
        top_k: state.topK,
        model_type: state.modelType,
        search_scope: scope,
      }),
    });
    renderFeed(data, t().searchFeedTitle(q), t().searchFeedSub);
  } catch (err) {
    el("feed-grid").innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
  }
}

function refreshActiveFeed() {
  const activeSearch = el("search-input").value.trim();
  if (state.mode === "search" && activeSearch) {
    return runSearch(activeSearch);
  }
  if (state.mode === "cold") {
    return runColdStart();
  }
  return runWarmRecommendation();
}

function populateCategories(categories) {
  state.categories = categories;
  const coldWrap = el("cold-categories");
  coldWrap.innerHTML = categories
    .map(
      (cat) => `<button type="button" class="topic-chip" data-cat="${escapeHtml(cat)}">${escapeHtml(cat)}</button>`
    )
    .join("");

  coldWrap.querySelectorAll(".topic-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      const cat = btn.dataset.cat;
      if (state.selectedCategories.has(cat)) {
        state.selectedCategories.delete(cat);
        btn.classList.remove("selected");
      } else {
        state.selectedCategories.add(cat);
        btn.classList.add("selected");
      }
      if (state.mode === "cold") {
        runColdStart();
      }
    });
  });

  const newCatSelect = el("new-item-category");
  newCatSelect.innerHTML = categories
    .map((cat) => `<option value="${escapeHtml(cat)}">${escapeHtml(cat)}</option>`)
    .join("");
}

function populateUsers(users, preserveSelection = false) {
  state.users = users;
  const current = state.selectedUserId;
  const sel = el("user-select");
  sel.innerHTML = users
    .map(
      (u) => `<option value="${escapeHtml(u.user_id)}">${escapeHtml(u.label)} (${t().readsCount(u.history_count)})</option>`
    )
    .join("");
  if (preserveSelection && current) {
    sel.value = current;
  } else if (users.length > 0) {
    state.selectedUserId = users[0].user_id;
    updateUserTags();
  }
}

function updateUserTags() {
  const userObj = state.users.find((u) => u.user_id === state.selectedUserId);
  const tagsEl = el("user-tags");
  if (!userObj) {
    tagsEl.innerHTML = "";
    return;
  }
  tagsEl.innerHTML = userObj.top_categories
    .map((c) => `<span class="pill pill-neutral">${escapeHtml(c)}</span>`)
    .join("");
}

function bindEvents() {
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyLanguage(btn.dataset.lang);
      refreshActiveFeed();
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const mode = btn.dataset.mode;
      el(`panel-${mode}`).classList.add("active");
      if (mode === "warm") {
        state.mode = "warm";
        runWarmRecommendation();
      } else if (mode === "cold") {
        state.mode = "cold";
        runColdStart();
      }
    });
  });

  el("user-select").addEventListener("change", (e) => {
    state.selectedUserId = e.target.value;
    state.mode = "warm";
    updateUserTags();
    runWarmRecommendation();
  });

  document.querySelectorAll(".model-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".model-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.modelType = btn.dataset.model;
      refreshActiveFeed();
    });
  });

  el("mmr-slider").addEventListener("input", (e) => {
    state.mmrLambda = parseFloat(e.target.value);
    el("mmr-value").textContent = state.mmrLambda.toFixed(2);
  });
  el("mmr-slider").addEventListener("change", () => refreshActiveFeed());

  el("topk-select").addEventListener("change", (e) => {
    state.topK = parseInt(e.target.value, 10);
    refreshActiveFeed();
  });

  el("search-btn").addEventListener("click", () => runSearch());
  el("search-scope")?.addEventListener("change", () => {
    if (el("search-input").value.trim()) runSearch();
  });
  el("search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearch();
  });
  el("clear-search-btn").addEventListener("click", () => {
    el("search-input").value = "";
    el("clear-search-btn").classList.add("hidden");
    const activeTab = document.querySelector(".tab-btn.active")?.dataset.mode || "warm";
    state.mode = activeTab === "cold" ? "cold" : "warm";
    refreshActiveFeed();
  });

  document.querySelectorAll(".chip-query").forEach((chip) => {
    chip.addEventListener("click", () => {
      const q = chip.dataset.query;
      el("search-input").value = q;
      runSearch(q);
    });
  });

  el("cold-submit-btn").addEventListener("click", () => {
    state.mode = "cold";
    runColdStart();
  });

  el("add-item-btn").addEventListener("click", async () => {
    const title = el("new-item-title").value.trim();
    const abstract = el("new-item-abstract").value.trim();
    const category = el("new-item-category").value;
    const banner = el("add-item-feedback");
    if (title.length < 3 || abstract.length < 5) {
      banner.textContent = t().needTitleAbstract;
      banner.classList.remove("hidden");
      return;
    }
    try {
      const created = await apiFetch("/api/items", {
        method: "POST",
        body: JSON.stringify({ title, abstract, category }),
      });
      banner.textContent = t().indexedMsg(created.title, created.news_id);
      banner.classList.remove("hidden");
      el("new-item-title").value = "";
      el("new-item-abstract").value = "";
    } catch (err) {
      banner.textContent = err.message;
      banner.classList.remove("hidden");
    }
  });

  el("modal-close-btn").addEventListener("click", closeArticleModal);
  el("article-modal").addEventListener("click", (e) => {
    if (e.target === el("article-modal")) closeArticleModal();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeArticleModal();
  });
}

function closeArticleModal() {
  el("article-modal").classList.add("hidden");
}

async function openArticleModal(newsId, reasonText = "") {
  const modal = el("article-modal");
  modal.classList.remove("hidden");
  el("modal-title").textContent = t().loadingArticle;
  el("modal-body").innerHTML = "";
  el("modal-related-grid").innerHTML = "";
  el("modal-action-feedback").classList.add("hidden");
  el("modal-external-link").classList.add("hidden");
  el("modal-mark-read-btn").classList.add("hidden");

  try {
    const detail = await apiFetch(`/api/article/${encodeURIComponent(newsId)}`);
    const art = detail.article;

    const catEl = el("modal-category");
    catEl.textContent = art.category;
    catEl.className = `cat-badge ${getCategoryClass(art.category)}`;
    el("modal-subcat").textContent = (art.subcategory || "").replace(/_/g, " ");
    el("modal-id").textContent = art.news_id;
    el("modal-title").textContent = art.title;

    const reasonEl = el("modal-reason");
    if (reasonText) {
      reasonEl.textContent = reasonText;
      reasonEl.classList.remove("hidden");
    } else {
      reasonEl.classList.add("hidden");
    }

    const bodyParts = [];
    if (detail.fetched_from_web) {
      bodyParts.push(`<p><em>${escapeHtml(t().webFetchedNote)}</em></p>`);
    }
    for (const p of detail.paragraphs) {
      bodyParts.push(`<p>${escapeHtml(p)}</p>`);
    }
    el("modal-body").innerHTML = bodyParts.join("");

    const extBtn = el("modal-external-link");
    if (art.url) {
      extBtn.href = art.url;
      extBtn.classList.remove("hidden");
    }

    const markBtn = el("modal-mark-read-btn");
    if (!art.news_id.startsWith("LIVE_") && state.selectedUserId) {
      markBtn.classList.remove("hidden");
      markBtn.onclick = async () => {
        const updatedUser = await apiFetch(`/api/users/${encodeURIComponent(state.selectedUserId)}/history`, {
          method: "POST",
          body: JSON.stringify({ news_id: art.news_id }),
        });
        const idx = state.users.findIndex((u) => u.user_id === updatedUser.user_id);
        if (idx >= 0) state.users[idx] = updatedUser;
        populateUsers(state.users, true);
        updateUserTags();
        const fb = el("modal-action-feedback");
        fb.textContent = t().markedReadMsg(updatedUser.label);
        fb.classList.remove("hidden");
        if (state.mode === "warm") {
          await runWarmRecommendation();
        }
      };
    }

    const relGrid = el("modal-related-grid");
    relGrid.innerHTML = (detail.related_items || [])
      .map(
        (rel) => `
        <div class="related-mini-card" data-news-id="${escapeHtml(rel.news_id)}">
          <div class="history-item-cat">${escapeHtml(rel.category)} &bull; ${Number(rel.score).toFixed(3)}</div>
          <div class="related-mini-title">${escapeHtml(rel.title)}</div>
        </div>
      `
      )
      .join("");
    relGrid.querySelectorAll(".related-mini-card").forEach((rc) => {
      rc.addEventListener("click", () => openArticleModal(rc.dataset.newsId, ""));
    });
  } catch (err) {
    el("modal-title").textContent = "Error";
    el("modal-body").innerHTML = `<p>${escapeHtml(err.message)}</p>`;
  }
}

async function init() {
  bindEvents();
  const [status, users] = await Promise.all([
    apiFetch("/api/status"),
    apiFetch("/api/users"),
  ]);
  state.lastStatus = status;

  el("dataset-badge").textContent = `${status.dataset_mode} (${status.catalog_size.toLocaleString()} bài viết)`;
  el("encoder-badge").textContent = status.live_query_encoder
    ? `Live: ${status.encoder_name}`
    : status.encoder_name;

  populateCategories(status.categories);
  populateUsers(users);
  applyLanguage(state.lang);
  await runWarmRecommendation();
}

init().catch((err) => {
  console.error(err);
  el("feed-grid").innerHTML = `<div class="empty-state">API connection error: ${escapeHtml(err.message)}</div>`;
});
