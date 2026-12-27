# LocalCampus AI — 3-Minute Demo & Pitch Script

**Audience:** University Vice Chancellor / Enterprise CTO  
**Tone:** Clear, practical, non-technical, evidence-based  
**Important Compliance Note:** Do **not** promise "100% guaranteed security" or "zero risk." Instead emphasize *improved privacy, reduced external data exposure, and greater institutional control*.

---

## 0:00 – 0:30 | The Problem (Sending Confidential Documents Outside Campus)

> "Good morning, everyone. Every university manages thousands of pages of sensitive PDFs — examination regulations, accreditation self-study reports, faculty policies, board minutes, and unpublished research drafts.
>
> Today, when staff or faculty paste those PDFs into public cloud AI tools to get quick answers, they are sending institutional documents outside the campus network. Even with good vendor terms, that introduces data governance questions, recurring per-user API costs, and a second risk: confident-sounding answers that invent policy rules or cite pages that do not exist."

## 0:30 – 1:05 | How LocalCampus AI Works (Plain Language)

> "We built **LocalCampus AI** to solve both problems on ordinary laptop or campus server hardware — with **no cloud AI API required**.
>
> Behind the scenes, three simple steps happen right on this machine:
> 1. It reads each PDF **page by page**, keeping track of exact page numbers and flagging scanned pages that need OCR.
> 2. It indexes short, searchable passages locally on disk.
> 3. When someone asks a question, a small open-weight language model (`Qwen2.5-3B-Instruct`, compressed to run on a normal CPU laptop) reads **only the matching passages** and drafts an answer."

## 1:05 – 2:00 | Live Demo Sequence (Click-by-Click)

*(Open **Document Chat** in the running Streamlit app.)*

1. **Upload PDF:** Show the uploaded document's filename, size, page count, and indexing status bar.
   > "This runs entirely on an 8th-Gen Intel CPU laptop with 16 GB RAM — no GPU, no internet needed once models are installed."
2. **Ask an answerable question** (e.g., *"What is the minimum attendance or credit requirement?"*):
   - Point to the concise answer, the **response time**, and the **expandable Source Citations**.
   > "Notice every factual answer shows the exact PDF page number, passage text, and relevance score — so a dean or registrar can verify the answer in two seconds instead of trusting a black box."
3. **Ask an unanswerable question** (e.g., *"What is the weather forecast for Mars next Tuesday?"*):
   - Show the refusal: *"I could not find this information in the uploaded document."*
   > "Just as important: when the answer isn't inside the PDF, LocalCampus AI declines to guess."

## 2:00 – 2:35 | Privacy, Control & Real Campus Use Cases

> "Because inference runs on campus-controlled hardware, universities gain **stronger privacy posture and operational control**: documents stay inside the local environment rather than leaving to third-party APIs. Of course, local software still depends on standard campus IT hygiene — device encryption, access permissions, and user policies — so it is not a magic guarantee of absolute security, but it significantly reduces external exposure.
>
> Practical campus uses include:
> - **Academic & Exam Office:** instant lookup of ordinances, grading rules, and credit transfer policies.
> - **Admissions & Student Helpdesk:** faster, cited answers from prospectus PDFs and fee circulars.
> - **Research & Legal:** reviewing long grant guidelines and MoU drafts before submission."

## 2:35 – 3:00 | Business Value & Next Step

> "For decision-makers, the value is straightforward: **predictable hardware cost instead of escalating per-token cloud bills, verifiable answers that lower compliance mistakes, and measurable quality** — our built-in Evaluation Dashboard benchmarks accuracy, hallucination rate, latency, and peak RAM across chunking configurations.
>
> My recommendation for a low-risk pilot is simple: start with one department handbook on a single local workstation, score 25 real staff questions, and expand only after the numbers prove value. Thank you — I'm happy to take questions."
