// "Check yourself" question cards (see src/styles/interview-notes.css).
//
// A question that names its answer takes the reader there:
//   <p data-answer="/tutorials/llm-fundamentals/tokenization-and-embeddings/#bpe-training"
//      data-from="BPE learns from" data-to="records the choices in order.">Question?</p>
// A click opens the page (or scrolls, on the same page) and flashes the passage that
// starts with data-from and ends with data-to. Both are the rendered text, so write
// "byte pair encoding", not "**byte pair encoding**". Without data-to, the passage is
// the rest of the block that contains data-from. The highlight lasts a few seconds. The link also carries a standard
// text fragment, so opening it in a new tab still highlights the passage.
//
// A question without data-answer keeps the older behavior: a click copies it, with
// the section and chapter added, so the reader can paste it into an AI assistant.
(() => {
  const STORE = 'cm-answer';
  const content = document.querySelector('.sl-markdown-content');

  // ---- Find and flash a passage ------------------------------------------------

  // Curly quotes and dashes in the prose should match straight ones in an attribute.
  const fold = (ch) => ({ '‘': "'", '’': "'", '“': '"', '”': '"', '–': '-', '—': '-', ' ': ' ' })[ch] ?? ch;

  // Flatten the readable text into one string with whitespace collapsed, and remember
  // which text node and offset each character came from.
  const flatten = (root) => {
    const chars = [];
    const map = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
      acceptNode: (node) =>
        node.parentElement.closest('.katex-mathml, aside.cm-iq, script, style, .cm-collapse-icon')
          ? NodeFilter.FILTER_REJECT
          : NodeFilter.FILTER_ACCEPT,
    });
    let lastSpace = true;
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const text = node.data;
      for (let i = 0; i < text.length; i++) {
        const ch = fold(text[i]);
        if (/\s/.test(ch)) {
          if (lastSpace) continue;
          chars.push(' ');
          lastSpace = true;
        } else {
          chars.push(ch.toLowerCase());
          lastSpace = false;
        }
        map.push([node, i]);
      }
    }
    return { text: chars.join(''), map };
  };

  const normalize = (s) => [...s.trim()].map(fold).join('').replace(/\s+/g, ' ').toLowerCase();

  const blockOf = (node) =>
    node.parentElement.closest('p, li, td, th, blockquote, figure, pre, dd, .katex-display') ?? node.parentElement;

  const findRange = (from, to) => {
    const { text, map } = flatten(content);
    const a = normalize(from);
    const start = text.indexOf(a);
    if (start < 0) return null;
    const range = document.createRange();
    range.setStart(...map[start]);
    if (to) {
      const b = normalize(to);
      const end = text.indexOf(b, start);
      if (end < 0) return null;
      const [node, offset] = map[end + b.length - 1];
      range.setEnd(node, offset + 1);
    } else {
      const block = blockOf(map[start][0]);
      range.setEndAfter(block.lastChild ?? block);
    }
    return range;
  };

  let clearTimer;
  const clearMarks = () => {
    for (const el of document.querySelectorAll('.cm-answer-math')) el.classList.remove('cm-answer-math');
    for (const mark of document.querySelectorAll('mark.cm-answer')) mark.replaceWith(...mark.childNodes);
    content?.normalize();
  };

  // Wrap every text node in the range in <mark>. Math is marked as a whole, because
  // wrapping KaTeX's inner spans would break its layout.
  const markRange = (range) => {
    const marks = [];
    const root = range.commonAncestorContainer.nodeType === 1
      ? range.commonAncestorContainer
      : range.commonAncestorContainer.parentElement;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (range.intersectsNode(node) && node.data.trim()) nodes.push(node);
    }
    for (let node of nodes) {
      const parent = node.parentElement;
      if (parent.closest('aside.cm-iq, .katex-mathml')) continue;
      const katex = parent.closest('.katex, .katex-display');
      if (katex) {
        katex.classList.add('cm-answer-math');
        marks.push(katex);
        continue;
      }
      if (node === range.endContainer && range.endOffset < node.length) node.splitText(range.endOffset);
      if (node === range.startContainer && range.startOffset > 0) node = node.splitText(range.startOffset);
      const mark = Object.assign(document.createElement('mark'), { className: 'cm-answer' });
      node.replaceWith(mark);
      mark.append(node);
      marks.push(mark);
    }
    return marks;
  };

  const flash = ({ from, to }) => {
    if (!content || !from) return false;
    clearTimeout(clearTimer);
    clearMarks();
    const range = findRange(from, to);
    if (!range) {
      console.warn('[check-yourself] answer text not found:', from, to);
      return false;
    }
    // A collapsed box hides its text, so open it first.
    for (let d = range.startContainer.parentElement.closest('details'); d; d = d.parentElement?.closest('details')) {
      d.open = true;
    }
    const marks = markRange(range);
    if (!marks.length) return false;
    // The highlight holds for 1 s and fades over 3 s (interview-notes.css).
    clearTimer = setTimeout(clearMarks, 4100);
    marks[0].scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' });
    return true;
  };

  // A question on another page left its passage here before navigating.
  const pending = (() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORE) ?? 'null');
      sessionStorage.removeItem(STORE);
      return saved?.path === location.pathname ? saved : null;
    } catch {
      return null;
    }
  })();
  if (pending) {
    // Let the browser finish its own jump to the #anchor first.
    const run = () => requestAnimationFrame(() => flash(pending));
    if (document.readyState === 'complete') run();
    else addEventListener('load', run, { once: true });
  }

  // ---- Question cards ------------------------------------------------------------

  const chapter = document.querySelector('h1')?.textContent.trim() ?? '';

  const sectionOf = (aside) => {
    for (let el = aside.previousElementSibling; el; el = el.previousElementSibling) {
      const h = el.matches('h2') ? el : el.querySelector?.(':scope > h2');
      if (h) return h.textContent.trim();
    }
    return '';
  };

  const promptFor = (question, section) => {
    const where = [section, chapter].filter(Boolean).join('” in “');
    return `${question}\n\nContext: I'm studying “${where}” in an LLM fundamentals course. ` +
      'Answer as you would in a technical interview: give the key idea first, then the reasoning.';
  };

  const copy = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      const area = Object.assign(document.createElement('textarea'), { value: text });
      area.style.cssText = 'position:fixed;opacity:0';
      document.body.append(area);
      area.select();
      const ok = document.execCommand('copy');
      area.remove();
      return ok;
    }
  };

  // The link a new tab gets: the page, plus a text fragment the browser highlights.
  const hrefFor = (target, from, to) => {
    const enc = (s) => encodeURIComponent(s.trim()).replace(/-/g, '%2D').replace(/,/g, '%2C');
    const directive = from ? `:~:text=${enc(from)}${to ? `,${enc(to)}` : ''}` : '';
    const url = new URL(target, location.href);
    return url.pathname + url.search + (url.hash || (directive ? '#' : '')) + directive;
  };

  const answerLink = (q) => {
    const target = q.dataset.answer;
    const from = q.dataset.from ?? '';
    const to = q.dataset.to ?? '';
    const link = Object.assign(document.createElement('a'), {
      className: 'cm-iq-btn',
      href: hrefFor(target, from, to),
      title: 'Go to the answer',
    });
    link.append(...q.childNodes);
    link.addEventListener('click', (event) => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      const url = new URL(target, location.href);
      if (url.pathname === location.pathname) {
        history.pushState(null, '', url.pathname + url.search + url.hash);
        if (!flash({ from, to }) && url.hash) {
          document.getElementById(decodeURIComponent(url.hash.slice(1)))?.scrollIntoView({ behavior: 'smooth' });
        }
        return;
      }
      try {
        sessionStorage.setItem(STORE, JSON.stringify({ path: url.pathname, from, to }));
      } catch {}
      location.href = url.pathname + url.search + url.hash;
    });
    q.append(link);
  };

  const copyButton = (q, question, section) => {
    const button = Object.assign(document.createElement('button'), {
      type: 'button',
      className: 'cm-iq-btn',
      title: 'Copy question to ask an AI',
    });
    button.append(...q.childNodes);
    const toast = Object.assign(document.createElement('span'), {
      className: 'cm-iq-toast',
      textContent: 'Copied',
    });
    toast.setAttribute('role', 'status');
    toast.hidden = true;
    let timer;
    button.addEventListener('click', async () => {
      if (!(await copy(promptFor(question, section)))) return;
      clearTimeout(timer);
      toast.hidden = false;
      q.dataset.copied = '';
      timer = setTimeout(() => {
        toast.hidden = true;
        delete q.dataset.copied;
      }, 1200);
    });
    q.append(button, toast);
  };

  for (const aside of document.querySelectorAll('.sl-markdown-content aside.cm-iq')) {
    const section = sectionOf(aside);
    for (const q of aside.querySelectorAll(':scope > p')) {
      q.classList.add('cm-iq-q');
      if (q.dataset.answer) answerLink(q);
      else copyButton(q, q.textContent.trim(), section);
    }
  }
})();
