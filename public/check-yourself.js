// "Check yourself" question cards (see src/styles/interview-notes.css).
// Clicking a question copies it and shows a brief "Copied" pop-up. The copied text
// carries the section and chapter so the reader can paste it into an AI assistant.
(() => {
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

  for (const aside of document.querySelectorAll('.sl-markdown-content aside.cm-iq')) {
    const section = sectionOf(aside);
    for (const q of aside.querySelectorAll(':scope > p')) {
      const question = q.textContent.trim();
      q.classList.add('cm-iq-q');
      // The whole card is the button, so the question stays readable as its label.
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
    }
  }
})();
