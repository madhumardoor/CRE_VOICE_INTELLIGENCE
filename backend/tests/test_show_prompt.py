from scripts.show_prompt import render


def test_show_prompt_shows_the_lead_details_and_the_real_prompt():
    out = render("Rahul Shetty", "Prime Spaces")
    assert "Hi Rahul from Prime Spaces, this is an AI assistant calling from" in out
    assert "SYSTEM PROMPT" in out and "VERIFIED COMPANY FACTS" in out and "Prime Spaces" in out
    assert "[user] yes, go ahead" in out


def test_show_prompt_for_a_known_category_includes_only_that_playbook():
    out = render("Anil", "Coastal Works", "inventory")
    assert "THEY HAVE SPACE" in out and "THEY NEED SPACE" not in out
    assert "broker" not in out.split("=== SYSTEM PROMPT")[0].lower()  # the spoken opener never says it
