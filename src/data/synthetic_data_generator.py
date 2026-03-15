"""
Synthetic Enterprise Communication Data Generator
Generates realistic corporate messages across departments with varied sentiment.
"""
import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config.settings import DATA_RAW, DEPARTMENTS, DATA_SOURCES

random.seed(42)

# ── Templates ──────────────────────────────────────────────────────────────────

POSITIVE_TEMPLATES = [
    "The {project} launch went exceptionally well! The team delivered outstanding results and {person} did a phenomenal job leading the initiative.",
    "Really impressed with the progress on {project}. Q{quarter} numbers are looking strong — revenue is up {pct}% YoY.",
    "Great collaboration between {dept1} and {dept2} this sprint. Morale is high and productivity has significantly improved.",
    "Excited to share that {person} closed the {company} deal worth ${amount}M! Huge win for the {dept} team.",
    "The new {tool} integration is working flawlessly. Engineering deserves a lot of credit for pushing this across the finish line.",
    "Customer satisfaction scores hit an all-time high of {score}%. {person}'s onboarding improvements are paying off.",
    "Board meeting feedback was overwhelmingly positive. Leadership is very confident in our {project} roadmap.",
    "Congratulations to the {dept} team for exceeding their Q{quarter} targets by {pct}%. Keep up the brilliant work!",
    "The {project} pilot results are in — {pct}% efficiency gain confirmed. Ready to scale to all regions.",
    "Thanks everyone for the heroic effort on the deadline. This team consistently goes above and beyond.",
]

NEUTRAL_TEMPLATES = [
    "Reminder: the weekly {dept} sync has been moved to Thursday at 2 PM. Please update your calendars accordingly.",
    "Attached is the updated project brief for {project}. Please review before Friday's standup meeting.",
    "FYI — {person} will be OOO from {date} to {date2}. {person2} will be the point of contact during this period.",
    "The Q{quarter} budget review meeting is scheduled for next Monday at 10 AM EST. All department heads please attend.",
    "Sharing the latest status update on {project}. We're tracking to plan with {pct}% of milestones completed.",
    "Please complete the mandatory compliance training by end of month. Contact HR if you have any questions.",
    "Monthly all-hands is confirmed for the {date}. Agenda will be shared 48 hours in advance.",
    "The {tool} system will undergo maintenance on {date} from 11 PM to 3 AM. Plan accordingly.",
    "New documentation for the {project} API has been published to the internal wiki. Check it out.",
    "Heads up: the {dept} team headcount plan for H{half} is under final review by Leadership.",
]

NEGATIVE_TEMPLATES = [
    "This is getting critical. The {project} delays are directly impacting our Q{quarter} revenue commitments.",
    "Seriously concerned about the {dept} team's attrition rate this quarter. We've lost {pct}% of senior talent.",
    "The {tool} outage yesterday caused major disruption. We need a post-mortem immediately — this cannot happen again.",
    "Customer escalation from {company}: they are threatening to churn. This is a {amount}M ARR at risk. Needs immediate attention.",
    "Morale in the {dept} team is at an all-time low following the reorg. People are looking externally.",
    "We missed the {project} deadline by 3 weeks and the client is furious. We need to own this and fix it fast.",
    "Budget overrun on {project} has reached {pct}% above forecast. Finance needs a full reconciliation by tomorrow.",
    "Security audit revealed critical vulnerabilities in the {tool} infrastructure. This is a P0 issue.",
    "The {dept} team is stretched thin and quality is suffering. We need to address resourcing immediately.",
    "Very disappointed with Q{quarter} sales performance — {pct}% below target. Root cause analysis needed this week.",
]

URGENCY_TEMPLATES = [
    "URGENT: Production database is down. All hands on deck — {person} please jump on immediately.",
    "ACTION REQUIRED: {company} contract expires in 48 hours. Legal and Sales need to sign off TODAY.",
    "ESCALATION: {person} flagged a compliance risk in the {project} workflow. Stop all releases until reviewed.",
    "CRITICAL: Data breach suspected in {dept} systems. Security team activated. {person} incident commander.",
    "HIGH PRIORITY: Board presentation in 2 hours and the {tool} demo environment is broken. Fix urgent.",
]

MEETING_NOTES_TEMPLATES = [
    (
        "Meeting: {project} Strategy Review | {date}\n"
        "Attendees: {person}, {person2}, {dept} leadership\n"
        "Key Points:\n"
        "- {project} is {status} relative to roadmap milestones\n"
        "- {dept1} raised concerns about resource allocation for Q{quarter}\n"
        "- {person} presented updated market analysis showing {pct}% growth opportunity\n"
        "- Decision: Increase investment in {project} by ${amount}K for next quarter\n"
        "Action Items:\n"
        "- {person}: Share revised timeline by {date2}\n"
        "- {dept} leads: Provide headcount plan by EOW\n"
        "Next Steps: Follow-up call scheduled for {date2}"
    ),
    (
        "Meeting: Q{quarter} Business Review | {date}\n"
        "Attendees: C-Suite, {dept} Heads\n"
        "Revenue Performance:\n"
        "- Total revenue: ${amount}M vs ${amount2}M target ({status})\n"
        "- {dept}: {pct}% of quota achieved\n"
        "- {dept2}: strong performance, {pct2}% above plan\n"
        "Key Risks:\n"
        "- {project} launch delay may impact H{half} targets\n"
        "- Competitive pressure from {company} increasing in enterprise segment\n"
        "- Talent gap in {dept} needs urgent attention\n"
        "Strategic Priorities for Next Quarter:\n"
        "1. Accelerate {project} delivery\n"
        "2. Strengthen {company} partnership\n"
        "3. Upskill {dept} team on new platform"
    ),
]

QUARTERLY_REPORT_TEMPLATES = [
    (
        "{company} Q{quarter} {year} Business Performance Update\n\n"
        "Executive Summary:\n"
        "This quarter demonstrated {overall_sentiment} performance across key business metrics. "
        "Total revenue reached ${amount}M, representing {pct}% growth year-over-year. "
        "{project} continues to be a strategic priority with strong customer adoption.\n\n"
        "Departmental Highlights:\n"
        "- Engineering: Successfully delivered {pct2}% of planned features. "
        "Technical debt reduction initiative is showing measurable improvements.\n"
        "- Sales: Closed {deals} new enterprise accounts. Pipeline looks {status} for next quarter.\n"
        "- HR: Employee engagement score at {score}%. Voluntary attrition at {pct3}%.\n"
        "- Finance: Operating margin improved to {margin}%. Cash position remains strong.\n\n"
        "Strategic Initiatives:\n"
        "{project} implementation is on track to deliver {pct4}% operational efficiency gains. "
        "Leadership remains committed to the long-term vision and investment strategy.\n\n"
        "Outlook:\n"
        "We enter Q{quarter2} with {confidence} confidence. Key focus areas include "
        "accelerating {project} rollout, deepening {company} partnership, and continuing "
        "to invest in our people and technology infrastructure."
    ),
]

# ── Name pools ─────────────────────────────────────────────────────────────────

PEOPLE = [
    "Sarah Chen", "Marcus Thompson", "Priya Sharma", "James O'Brien",
    "Elena Rodriguez", "David Kim", "Aisha Patel", "Robert Walsh",
    "Mei-Lin Zhang", "Carlos Mendez", "Nina Petrov", "Alex Johnson",
    "Fatima Al-Hassan", "Tom Bradley", "Yuki Tanaka",
]

PROJECTS = [
    "Project Atlas", "Horizon Initiative", "Phoenix Relaunch", "Nexus Platform",
    "Project Orion", "DataBridge Migration", "CloudShift", "Project Titan",
    "Fusion Analytics", "Project Lighthouse",
]

COMPANIES = [
    "TechVision Inc", "GlobalEdge Partners", "Pinnacle Solutions",
    "Vertex Dynamics", "NovaStar Group", "MetaCom Enterprise",
]

TOOLS = [
    "Salesforce", "JIRA", "Confluent Kafka", "AWS Lambda",
    "Tableau", "ServiceNow", "Slack", "Snowflake",
]

# ── Helpers ────────────────────────────────────────────────────────────────────

def _fill(template: str) -> str:
    """Fill template placeholders with random values."""
    def rand_date(start_offset=0):
        d = datetime.now() - timedelta(days=random.randint(start_offset, start_offset + 30))
        return d.strftime("%B %d, %Y")

    replacements = {
        "{project}":   random.choice(PROJECTS),
        "{person}":    random.choice(PEOPLE),
        "{person2}":   random.choice(PEOPLE),
        "{dept}":      random.choice(DEPARTMENTS),
        "{dept1}":     random.choice(DEPARTMENTS),
        "{dept2}":     random.choice(DEPARTMENTS),
        "{company}":   random.choice(COMPANIES),
        "{tool}":      random.choice(TOOLS),
        "{quarter}":   str(random.randint(1, 4)),
        "{quarter2}":  str(random.randint(1, 4)),
        "{half}":      str(random.randint(1, 2)),
        "{pct}":       str(random.randint(5, 45)),
        "{pct2}":      str(random.randint(5, 45)),
        "{pct3}":      str(random.randint(2, 15)),
        "{pct4}":      str(random.randint(10, 50)),
        "{amount}":    str(random.randint(1, 50)),
        "{amount2}":   str(random.randint(1, 50)),
        "{deals}":     str(random.randint(3, 25)),
        "{score}":     str(random.randint(60, 95)),
        "{margin}":    str(random.randint(12, 35)),
        "{date}":      rand_date(0),
        "{date2}":     rand_date(7),
        "{year}":      "2025",
        "{status}":    random.choice(["on track", "slightly behind", "ahead of schedule", "at risk"]),
        "{overall_sentiment}": random.choice(["strong", "solid", "mixed", "challenging"]),
        "{confidence}": random.choice(["high", "cautious", "strong", "moderate"]),
    }
    for k, v in replacements.items():
        template = template.replace(k, v)
    return template


def _make_record(text: str, source: str, dept: str, ts: datetime, sentiment_hint: str) -> dict:
    return {
        "id":             str(uuid.uuid4()),
        "source":         source,
        "department":     dept,
        "timestamp":      ts.isoformat(),
        "text":           text,
        "sentiment_hint": sentiment_hint,   # ground-truth label for evaluation
    }


def generate_emails(n: int = 80) -> list:
    records = []
    start = datetime.now() - timedelta(days=180)
    pools = [
        (POSITIVE_TEMPLATES, "positive", 0.35),
        (NEUTRAL_TEMPLATES,  "neutral",  0.40),
        (NEGATIVE_TEMPLATES, "negative", 0.20),
        (URGENCY_TEMPLATES,  "negative", 0.05),
    ]
    weights = [p[2] for p in pools]
    for _ in range(n):
        pool, hint, _ = random.choices(pools, weights=weights, k=1)[0]
        text = _fill(random.choice(pool))
        dept = random.choice(DEPARTMENTS)
        ts   = start + timedelta(days=random.randint(0, 180), hours=random.randint(8, 18))
        records.append(_make_record(text, "email", dept, ts, hint))
    return records


def generate_slack_messages(n: int = 120) -> list:
    records = []
    start = datetime.now() - timedelta(days=180)
    slack_positives = [
        "Just saw the {project} metrics — absolutely crushing it 🚀",
        "Shoutout to {person} for helping debug the {tool} issue so quickly!",
        "The {dept} team is such a great group to collaborate with. Super responsive.",
        "Huge thanks to {person} — the client call went really well 🎉",
        "Q{quarter} pipeline is looking amazing. {person} is on fire this quarter!",
    ]
    slack_neutrals = [
        "Hey {person}, can you share the latest {project} deck?",
        "Reminder: {dept} all-hands is at 3 PM today.",
        "Anyone else having issues with {tool}? Seems slow.",
        "FYI the {project} PR is ready for review.",
        "Working from home today, ping me on Slack for anything urgent.",
    ]
    slack_negatives = [
        "The {tool} is broken again... third time this week 😤",
        "Really frustrated with the {project} delays. We need to talk.",
        "This process is way too slow. We're losing deals because of {dept} bottlenecks.",
        "Not happy with how the client meeting went. We need to do better.",
        "burnout is real... the workload this quarter has been unsustainable 😔",
    ]
    pools = [
        (slack_positives, "positive", 0.35),
        (slack_neutrals,  "neutral",  0.45),
        (slack_negatives, "negative", 0.20),
    ]
    weights = [p[2] for p in pools]
    for _ in range(n):
        pool, hint, _ = random.choices(pools, weights=weights, k=1)[0]
        text = _fill(random.choice(pool))
        dept = random.choice(DEPARTMENTS)
        ts   = start + timedelta(days=random.randint(0, 180), hours=random.randint(8, 22))
        records.append(_make_record(text, "slack", dept, ts, hint))
    return records


def generate_meeting_notes(n: int = 30) -> list:
    records = []
    start = datetime.now() - timedelta(days=180)
    for _ in range(n):
        template = random.choice(MEETING_NOTES_TEMPLATES)
        text = _fill(template)
        dept = random.choice(DEPARTMENTS)
        ts   = start + timedelta(days=random.randint(0, 180))
        hint = random.choice(["positive", "neutral", "neutral", "negative"])
        records.append(_make_record(text, "meeting_notes", dept, ts, hint))
    return records


def generate_quarterly_reports(n: int = 8) -> list:
    records = []
    start = datetime.now() - timedelta(days=365)
    for _ in range(n):
        template = random.choice(QUARTERLY_REPORT_TEMPLATES)
        text = _fill(template)
        dept = "Leadership"
        ts   = start + timedelta(days=random.randint(0, 365))
        hint = random.choice(["positive", "neutral", "negative"])
        records.append(_make_record(text, "quarterly_report", dept, ts, hint))
    return records


def generate_and_save():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    all_records = []

    emails   = generate_emails(80)
    slack    = generate_slack_messages(120)
    meetings = generate_meeting_notes(30)
    reports  = generate_quarterly_reports(8)

    # Save per-source
    for source_name, data in [("emails", emails), ("slack_messages", slack),
                               ("meeting_notes", meetings), ("quarterly_reports", reports)]:
        path = DATA_RAW / f"{source_name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"✅ Saved {len(data)} {source_name} records → {path}")

    # Save combined
    all_records = emails + slack + meetings + reports
    combined_path = DATA_RAW / "combined.json"
    with open(combined_path, "w") as f:
        json.dump(all_records, f, indent=2)
    print(f"\n📦 Total records: {len(all_records)} → {combined_path}")
    return all_records


if __name__ == "__main__":
    generate_and_save()
