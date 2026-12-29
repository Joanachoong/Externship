// Validation shared by the frontend and its data-contract checks.
export const FIELD_IDS = ["pros", "cons", "summary", "advice_to_management"];
export const SENTIMENTS = ["positive", "neutral", "negative"];

export function validateReport(data) {
  if (data?.schemaVersion !== 2 || data.meta?.chartScope !== "Glassdoor only" ||
      !Array.isArray(data.themes) || !data.themes.length || !Array.isArray(data.fields) ||
      !Array.isArray(data.distributions)) throw new Error("Expected the revised Glassdoor-only results.");
  if (!Number.isInteger(data.meta.reviewCount) || data.meta.reviewCount < 1 ||
      !/^[a-f0-9]{64}$/.test(data.meta.sourceSha256)) throw new Error("Invalid source metadata.");
  const themeIds = new Set(data.themes.map((theme) => theme.id));
  if (themeIds.size !== data.themes.length || data.themes.some((theme) =>
    typeof theme.title !== "string" || !theme.title || !/^#[a-f0-9]{6}$/i.test(theme.color))) {
    throw new Error("Invalid or duplicated theme names/colors.");
  }
  if (data.fields.length !== FIELD_IDS.length || new Set(data.fields.map((field) => field.id)).size !== FIELD_IDS.length) {
    throw new Error("Expected one result for each of the four fields.");
  }
  let nonblank = 0;
  let missing = 0;
  for (const id of FIELD_IDS) {
    const field = data.fields.find((item) => item.id === id);
    if (!field || !Number.isInteger(field.available) || field.available < 0 ||
        !Number.isInteger(field.missing) || field.missing < 0 ||
        field.available + field.missing !== data.meta.reviewCount || !Array.isArray(field.themes)) {
      throw new Error(`Incomplete ${id} results.`);
    }
    nonblank += field.available;
    missing += field.missing;
    if (SENTIMENTS.some((label) => !Number.isInteger(field.sentiment?.[label]) || field.sentiment[label] < 0) ||
        SENTIMENTS.reduce((sum, label) => sum + field.sentiment[label], 0) !== field.available) {
      throw new Error(`Sentiment totals do not match ${id}.`);
    }
    if (!Number.isInteger(field.coverage?.labeled) || !Number.isInteger(field.coverage?.unlabeled) ||
        field.coverage.labeled < 0 || field.coverage.unlabeled < 0 ||
        field.coverage.labeled + field.coverage.unlabeled !== field.available) throw new Error(`Invalid ${id} coverage.`);
    if (!Number.isInteger(field.themeAssignments) || field.themeAssignments < 0 ||
        field.themes.reduce((sum, theme) => sum + theme.count, 0) !== field.themeAssignments ||
        new Set(field.themes.map((theme) => theme.id)).size !== field.themes.length) throw new Error(`Invalid ${id} assignment count.`);
    for (const theme of field.themes) {
      if (!themeIds.has(theme.id) || !Number.isInteger(theme.count) || theme.count < 1 || theme.count > field.available ||
          !Number.isFinite(theme.percent) || !Number.isFinite(theme.assignmentPercent) ||
          Math.abs(theme.percent - (field.available ? 100 * theme.count / field.available : 0)) > .051 ||
          Math.abs(theme.assignmentPercent - (field.themeAssignments ? 100 * theme.count / field.themeAssignments : 0)) > .051) {
        throw new Error(`Inconsistent theme percentages for ${id}.`);
      }
    }
    for (const kind of ["sentiment", "themes"]) {
      if (field.charts?.[kind] !== `assets/glassdoor/${id}-${kind}.svg`) throw new Error(`Unexpected ${id} chart path.`);
    }
    const distribution = data.distributions.filter((row) => row.field === id);
    if (distribution.length !== themeIds.size || new Set(distribution.map((row) => row.theme)).size !== themeIds.size) {
      throw new Error(`Incomplete ${id} distribution.`);
    }
    for (const row of distribution) {
      const actual = field.themes.find((theme) => theme.id === row.theme);
      if (!themeIds.has(row.theme) || row.count !== (actual?.count ?? 0) || row.percent !== (actual?.percent ?? 0) ||
          row.assignmentPercent !== (actual?.assignmentPercent ?? 0)) throw new Error(`Distribution mismatch for ${id}.`);
    }
  }
  if (nonblank !== data.meta.nonblankFields || missing !== data.meta.missingFields) throw new Error("Field totals do not reconcile.");
  return data;
}
