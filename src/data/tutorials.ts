// The tutorials, in the order they appear on the homepage and the Tutorials page.
import { getCollection, render } from 'astro:content';

export type Level = 'foundations' | 'advanced';

export const levels: { id: Level; title: string }[] = [
  { id: 'foundations', title: 'Foundations' },
  { id: 'advanced', title: 'Advanced' },
];

const series: { slug: string; level: Level; title: string; blurb: string; topics: string }[] = [
  {
    slug: 'machine-learning-basics',
    level: 'foundations',
    title: 'Machine Learning Fundamentals',
    blurb: 'Learn how models learn from data, how to tell if they work, and how the common methods differ.',
    topics: 'ML basics supervised unsupervised classification statistics',
  },
  {
    slug: 'deep-learning-fundamentals',
    level: 'foundations',
    title: 'Deep Learning Fundamentals',
    blurb: 'Learn how deep networks are built and trained, from optimization to transformers and diffusion models.',
    topics: 'DL neural networks computer vision generative models',
  },
  {
    slug: 'llm-fundamentals',
    level: 'foundations',
    title: 'LLM Fundamentals',
    blurb: 'Build a clear mental model of how large language models work.',
    topics: 'large language models NLP GPT transformers',
  },
  {
    slug: 'rl-fundamentals',
    level: 'foundations',
    title: 'Reinforcement Learning Fundamentals',
    blurb: 'Learn how agents make decisions, from bandits and value functions to deep RL and human feedback.',
    topics: 'RL agents control',
  },
  {
    slug: 'llm-deep-dive',
    level: 'advanced',
    title: 'LLM Deep Dive',
    blurb: 'Go beyond the basics to understand how frontier models are built, trained, evaluated and served at scale.',
    topics: 'large language models NLP GPT transformers',
  },
  {
    slug: 'rl-for-llm-agents',
    level: 'advanced',
    title: 'Training Tool-Using Agent With RL',
    blurb: 'Build a store simulator and train an agent to complete exchanges, recover from tool failures, and learn new policies.',
    topics: 'reinforcement learning LLM agents tool use project',
  },
];

const docs = await getCollection('docs', (e) => e.id.startsWith('tutorials/'));

export const tutorials = series.map((s) => ({
  ...s,
  href: `/tutorials/${s.slug}/`,
  chapters: docs
    // Project notebooks share the URL prefix but live outside the tutorial's folder.
    .filter((e) => e.filePath?.includes(`/tutorials/${s.slug}/`) && e.id !== `tutorials/${s.slug}`)
    .sort((a, b) => (a.data.sidebar?.order ?? 0) - (b.data.sidebar?.order ?? 0)),
}));

const SKIP = new Set(['Key takeaways', 'Python source']);
const plain = (s: string) => s.replace(/\[([^\]]+)\]\([^)]+\)/g, '$1').replace(/<[^>]+>|[*_`]/g, '').replace(/&amp;/g, '&').trim();

/**
 * Sections of one chapter as [heading, anchor, terms]. The terms are the words the section
 * puts in bold, which is where a chapter defines something, with their abbreviation if given.
 */
function sections(body: string, headings: { depth: number; slug: string; text: string }[]) {
  const found: [string, string, string[]][] = [];
  const seen = new Set<string>();
  let next = 0;
  let inFence = false;
  for (const line of body.split('\n')) {
    if (/^\s*(```|~~~)/.test(line)) inFence = !inFence;
    if (inFence) continue;
    // "##" sections shown as deep-dive cards are raw HTML, so Astro does not list them as headings.
    const card = line.match(/<h2 class="cm-collapse-title" id="([^"]+)">(.*?)<\/h2>/);
    if (card) found.push([plain(card[2]), card[1], []]);
    else if (/^#{1,6}\s/.test(line)) {
      const h = headings[next++];
      if (h) found.push([h.text, h.slug, []]);
    } else {
      const section = found.at(-1);
      for (const m of line.matchAll(/\*\*([^*$]{2,40})\*\*(?:(?:,? or | \()\[?([A-Z][A-Za-z0-9-]{1,9})\b(?: ([a-z]+))?)?/g)) {
        const term = plain(m[1]);
        if (!section || SKIP.has(section[0]) || seen.has(term.toLowerCase()) || /[.:,]$/.test(term)) continue;
        seen.add(term.toLowerCase());
        // "key-value cache, or KV cache" keeps the shared last word.
        const short = m[3] && term.endsWith(` ${m[3]}`) ? `${m[2]} ${m[3]}` : m[2];
        // Two capitals mark an abbreviation. One capital is usually an author's name.
        section[2].push(short && /[A-Z].*[A-Z]/.test(m[2]) ? `${term} (${short})` : term);
      }
    }
  }
  return found.filter(([text]) => !SKIP.has(text));
}

/** Chapters, sections and defined terms of every tutorial, for the search on the Tutorials page. */
export const searchIndex = () =>
  Promise.all(
    tutorials.map(async (t) => ({
      slug: t.slug,
      chapters: await Promise.all(
        t.chapters.map(async (c) => ({
          title: c.data.title,
          href: `/${c.id}/`,
          sections: sections(c.body ?? '', (await render(c)).headings),
        })),
      ),
    })),
  );
