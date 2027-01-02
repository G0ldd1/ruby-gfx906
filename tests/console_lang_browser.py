"""Optional offline browser test of the console's languages. Set RUBY_BROWSER to a local Chromium if needed.

Every page is opened in every language. A phrase the console shows that the language's file does not have
is listed, so a new English phrase is seen here before a release. Names (models, cards) are expected."""
import os
import sys
from playwright.sync_api import sync_playwright, expect
from console224_test import fixture

NAMES = {"AMD Instinct MI50", "Ruby", "qwen4-35b", "qwen3.8-27b", "glimmer-30b", "inkling-2", "note", "sample"}
PAGES = ("Overview", "Models", "Requests", "Performance", "Playground", "Settings", "Diagnostics")


def run():
    with fixture() as (srv, calls), sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("RUBY_BROWSER") or None,
                                     args=["--disable-gpu", "--disable-background-networking"])
        url = "http://127.0.0.1:%s/" % srv.server_port
        # The browser's language is used, and nothing is stored for it.
        p = browser.new_context(locale="fr-FR", viewport={"width": 390, "height": 844}).new_page()
        p.set_default_timeout(6500)
        errors = []
        p.on("pageerror", lambda e: errors.append(str(e)))
        p.goto(url)
        expect(p.locator("#login button")).to_have_text("Se connecter")
        assert p.evaluate("document.documentElement.lang") == "fr" and p.evaluate("!localStorage.length")
        p.fill("[name=key]", "fixture-user")
        p.fill("[name=admin]", "fixture-admin")
        p.click("#login button")
        expect(p.locator("header h1")).to_have_text("Aperçu")
        for code in ("fr", "de"):   # every language but English
            p.select_option("#lang", code)
            expect(p.locator("html")).to_have_attribute("lang", code)
            missing = set()
            for tab in PAGES:
                link = p.locator('nav a[href="#' + tab + '"]')
                if not link.is_visible():
                    p.click("#more")
                link.click()
                p.wait_for_timeout(300)
                if tab == "Settings":
                    p.click("#plan button")
                    p.wait_for_timeout(500)
                assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth"), (code, tab)
                missing |= set(p.evaluate("[...lang.missing]"))
            assert missing <= NAMES, (code, sorted(missing - NAMES))
            # Numbers over 999 have the language's own separator, a dot in German.
            for text in ("fmt(32768)+' tokens a chat, one chat at a time'", "fmt(8192)+' tokens a chat, '+fmt(4)+' chats at once'"):
                text = "'sample, '+" + text
                assert p.evaluate("lang.translate(%s)!==%s" % (text, text)), (code, p.evaluate(text))
            assert p.evaluate("localStorage.lang") == (None if code == "fr" else code)
        # What the person and the model write is left alone, and English comes back whole.
        p.click('nav a[href="#Playground"]')
        p.fill("textarea", "Models")
        p.click("#play .primary")
        expect(p.locator("#conversation .turn.user div").first).to_have_text("Models")
        p.select_option("#lang", "en")
        expect(p.locator("header h1")).to_have_text("Playground")
        expect(p.locator("#conversation")).to_contain_text("Simulated reply")
        p.select_option("#lang", "fr")
        assert p.evaluate("!localStorage.length") and not errors, errors
        browser.close()
    print("PASS French and German, every page, nothing left in English, storage only for a choice")


if __name__ == "__main__":
    run()
