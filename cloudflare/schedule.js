// Splitline backup scheduler — Cloudflare Worker (free plan).
//
// GitHub's built-in cron (on.schedule) sometimes drops runs entirely.
// This worker wakes up hourly at minute :37 UTC (= :07 IST), and 7 minutes
// after each edition slot (06:00, 11:00, 15:00, 20:00 IST) checks whether
// GitHub already ran the workflow. If not (or it failed), it dispatches the
// workflow via the GitHub API.
//
// Setup (one time, in the Cloudflare dashboard):
//   1. Create a Worker from this file (Workers & Pages -> Create -> Worker).
//   2. Settings -> Variables and Secrets -> add secret GH_DISPATCH_TOKEN
//      (fine-grained GitHub PAT, this repo only, Actions: read/write).
//   3. Settings -> Triggers -> Add Cron Trigger:  37 * * * *
// The single hourly cron fits the free plan's trigger limit; the slot
// filtering below ensures it only acts near real drop times.

const OWNER = "DHYEY3559";
const REPO = "splitline";
const WORKFLOW = "refresh.yml";
const API = `https://api.github.com/repos/${OWNER}/${REPO}/actions/workflows/${WORKFLOW}`;

// Edition drop slots in IST minutes-of-day: 06:00, 11:00, 15:00, 20:00.
const SLOT_MINUTES_IST = [360, 660, 900, 1200];
const SLOT_WINDOW_MINUTES = 15; // act only within 15 min after a slot
const RECENT_RUN_MINUTES = 25; // a run this recent counts as "already handled"

async function recentRunHandled(token) {
  const res = await fetch(`${API}/runs?per_page=5`, {
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
    },
  });
  if (!res.ok) return false;
  const data = await res.json();
  const latest = (data.workflow_runs || [])[0];
  if (!latest) return false;
  const ageMinutes = (Date.now() - Date.parse(latest.created_at)) / 60000;
  if (ageMinutes > RECENT_RUN_MINUTES) return false;
  // Still running/queued, or finished successfully -> handled.
  return latest.status !== "completed" || latest.conclusion === "success";
}

async function dispatch(token) {
  const res = await fetch(`${API}/dispatches`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Accept: "application/vnd.github+json",
      "Content-Type": "application/json",
      "X-GitHub-Api-Version": "2022-11-28",
    },
    body: JSON.stringify({ ref: "main" }),
  });
  return res.status;
}

export default {
  async scheduled(event, env, ctx) {
    const now = new Date();
    const istMinutes =
      (now.getUTCHours() * 60 + now.getUTCMinutes() + 330) % 1440; // UTC+5:30
    const inSlotWindow = SLOT_MINUTES_IST.some(
      (slot) => istMinutes >= slot && istMinutes < slot + SLOT_WINDOW_MINUTES
    );
    if (!inSlotWindow) return;

    const token = env.GH_DISPATCH_TOKEN;
    if (!token) {
      console.error("GH_DISPATCH_TOKEN secret is not set");
      return;
    }

    if (await recentRunHandled(token)) {
      console.log(`slot at IST minute ${istMinutes}: GitHub run already handled it`);
      return;
    }

    const status = await dispatch(token);
    console.log(`slot at IST minute ${istMinutes}: dispatched workflow, HTTP ${status}`);
  },
};
