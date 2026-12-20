from book_tutor.rag import search

SLIDES = "slide_erasmus.pdf"
REPORT = "report.pdf"   # <- use the exact file name of the report in data/raw
K = 5                   # same k the agent uses

# (question, list of (document, page) pairs that contain the answer)
TESTS = [
    # --- Erasmus slides ---
    ("Quanto è la borsa mensile con ISEE sotto 30.000 euro?", [(SLIDES, 8)]),
    ("Qual è il periodo minimo di mobilità per non restituire la borsa?", [(SLIDES, 10)]),
    ("Quanti CFU devo ottenere al mese per mantenere la borsa?", [(SLIDES, 6), (SLIDES, 10)]),
    ("Posso preparare la tesi durante l'Erasmus italiano?", [(SLIDES, 3), (SLIDES, 5)]),
    ("Quali dati servono per firmare il contratto finanziario?", [(SLIDES, 7)]),
    ("Cosa devo fare al rientro a Firenze?", [(SLIDES, 12)]),
    ("Qual è il numero di telefono dell'ufficio mobilità?", [(SLIDES, 14)]),
    ("Ho un ISEE di 30.000,50 euro, quanto ricevo?", [(SLIDES, 8)]),
    ("My agreement said 120 days but I stayed 117, do I pay anything back?", [(SLIDES, 10)]),
    ("Can I call the mobility office on Friday?", [(SLIDES, 14)]),
    ("Can I withdraw my withdrawal?", [(SLIDES, 10)]),
    # --- VAPT report ---
    ("What is the CVSS score of the SQL injection?", [(REPORT, 8)]),
    ("What is the CVSS score of the XSS?", [(REPORT, 6)]),
    ("Did the payload ' UNION SELECT NULL # work?", [(REPORT, 11), (REPORT, 12)]),
    ("Which payloads were blocked by the security mechanism?", [(REPORT, 9)]),
    ("When was the security assessment done?", [(REPORT, 1)]),
    ("Quale database usa l'applicazione?", [(REPORT, 4), (REPORT, 5), (REPORT, 8)]),
    ("Which vulnerability has priority 1?", [(REPORT, 17)]),
    ("How do you fix the SQL injection?", [(REPORT, 15)]),
    ("Which Docker image was tested?", [(REPORT, 4)]),
]

# Questions whose answer is in NO document: used to calibrate MAX_DISTANCE
UNANSWERABLE = [
    "Qual è la scadenza per fare domanda di Erasmus italiano?",
    "What is the capital of Australia?",
    "Come si cucina la carbonara?",
]


def rank_of_first_hit(results: list[dict], expected: list[tuple]) -> int | None:
    """Position (1-based) of the first correct result, or None if none is correct."""
    for i, r in enumerate(results, start=1):
        if (r["source"], r["page"]) in expected:
            return i
    return None


def main():
    hit3 = hit5 = 0
    rr_sum = 0.0
    hit_distances = []

    print("=== Answerable questions ===")
    for question, expected in TESTS:
        results = search(question, k=K)
        rank = rank_of_first_hit(results, expected)

        if rank:
            hit5 += 1
            hit3 += rank <= 3
            rr_sum += 1 / rank
            hit_distances.append(results[rank - 1]["distance"])

        status = f"rank {rank}" if rank else "MISS"
        print(f"{status:7} top_dist={results[0]['distance']:.3f} | {question}")
        if not rank or rank > 3:
            top3 = [(r["source"], r["page"]) for r in results[:3]]
            print(f"        expected {expected}, top3 {top3}")

    print("\n=== Not in the documents ===")
    no_answer_distances = []
    for question in UNANSWERABLE:
        d = search(question, k=1)[0]["distance"]
        no_answer_distances.append(d)
        print(f"top_dist={d:.3f} | {question}")

    n = len(TESTS)
    print(f"\nhit@3 = {hit3}/{n}   hit@5 = {hit5}/{n}   MRR = {rr_sum / n:.2f}")
    if hit_distances:
        print(f"Highest distance of a correct hit:      {max(hit_distances):.3f}")
    print(f"Lowest distance of an unanswerable top: {min(no_answer_distances):.3f}")
    print("-> set MAX_DISTANCE between these two numbers (only possible if the first is lower)")


if __name__ == "__main__":
    main()