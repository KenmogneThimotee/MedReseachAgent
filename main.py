from main_graph import MedResearchSystem


def main():
    import logging

    logging.basicConfig(level=logging.INFO)

    system = MedResearchSystem()

    test_papers = [
        {
            "id": "paper_0",
            "text": (
                "Patient Population: 200 women aged 18-45 with PCOS. "
                "Intervention: Metformin 1500mg daily for 12 weeks. "
                "Comparison: Placebo group of 100 women. "
                "Outcome: Improved ovulation rates (OR 2.3, 95% CI 1.5-3.5)."
            ),
            "images": [],
        },
    ]

    for step_name, step_desc, state in system.process_research_query_streaming(
        "efficacy of metformin for PCOS", test_papers
    ):
        print(f"[{step_name}] {step_desc}")

    print(f"\nQA Score: {state['qa_score']:.2f}")
    print(f"Report: {state['final_report'][:200]}...")


if __name__ == "__main__":
    main()
