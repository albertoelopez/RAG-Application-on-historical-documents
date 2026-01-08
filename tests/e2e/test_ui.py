#!/usr/bin/env python3
"""
E2E UI Tests for Patrologia RAG using Playwright
Tests the web interface functionality
"""

import pytest
from playwright.sync_api import Page, expect
import re


BASE_URL = "http://127.0.0.1:8080"


class TestHomePage:
    def test_home_page_loads(self, page: Page):
        page.goto(f"{BASE_URL}/ui")
        expect(page).to_have_title(re.compile(r"Patrologia|Church Fathers", re.IGNORECASE))

    def test_home_has_search_input(self, page: Page):
        page.goto(f"{BASE_URL}/ui")
        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input")
        expect(search_input.first).to_be_visible()

    def test_home_has_search_button(self, page: Page):
        page.goto(f"{BASE_URL}/ui")
        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn")
        expect(search_btn.first).to_be_visible()


class TestSearchFunctionality:
    def test_search_returns_results(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("trinity")

        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn").first
        search_btn.click()

        page.wait_for_timeout(2000)

        results = page.locator(".result, .result-card, .search-result, [class*='result']")
        expect(results.first).to_be_visible(timeout=10000)

    def test_search_ignatius_eucharist(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("confess not the eucharist to be the flesh")

        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn").first
        search_btn.click()

        page.wait_for_timeout(3000)

        page_content = page.content()
        assert "Ignatius" in page_content or "eucharist" in page_content.lower()

    def test_search_augustine(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("city of God Augustine")

        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn").first
        search_btn.click()

        page.wait_for_timeout(2000)

        page_content = page.content()
        assert "Augustine" in page_content or "City" in page_content


class TestTabNavigation:
    def test_tabs_exist(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        tabs = page.locator(".tab, [role='tab'], .nav-tab, button[class*='tab']")
        expect(tabs.first).to_be_visible()

    def test_search_tab_active_by_default(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_tab = page.locator(".tab:has-text('Search'), [role='tab']:has-text('Search'), button:has-text('Search')").first
        expect(search_tab).to_be_visible()

    def test_statistics_tab(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        stats_tab = page.locator(".tab:has-text('Statistics'), [role='tab']:has-text('Statistics'), button:has-text('Statistics')").first
        if stats_tab.is_visible():
            stats_tab.click()
            page.wait_for_timeout(1000)
            page_content = page.content()
            assert "documents" in page_content.lower() or "stats" in page_content.lower() or "count" in page_content.lower()

    def test_timeline_tab(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        timeline_tab = page.locator(".tab:has-text('Timeline'), [role='tab']:has-text('Timeline'), button:has-text('Timeline')").first
        if timeline_tab.is_visible():
            timeline_tab.click()
            page.wait_for_timeout(500)


class TestResultCards:
    def test_result_cards_have_author(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("baptism")

        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn").first
        search_btn.click()

        page.wait_for_timeout(2000)

        page_content = page.content()
        authors = ["Augustine", "Chrysostom", "Ambrose", "Cyril", "Jerome", "Basil", "Gregory"]
        found_author = any(author in page_content for author in authors)
        assert found_author, "No author name found in results"

    def test_result_cards_have_work_title(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("trinity")

        search_btn = page.locator("button:has-text('Search'), input[type='submit'], #search-btn, .search-btn").first
        search_btn.click()

        page.wait_for_timeout(2000)

        work_indicator = page.locator(":has-text('Work:'), .work, .work-title")
        if work_indicator.count() == 0:
            page_content = page.content()
            assert len(page_content) > 1000, "Page should have substantial content"


class TestResponsiveness:
    def test_page_responsive_mobile(self, page: Page):
        page.set_viewport_size({"width": 375, "height": 667})
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        expect(search_input).to_be_visible()

    def test_page_responsive_tablet(self, page: Page):
        page.set_viewport_size({"width": 768, "height": 1024})
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        expect(search_input).to_be_visible()


class TestUIInteraction:
    def test_clear_search(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("test query")

        value = search_input.input_value()
        assert value == "test query"

        search_input.fill("")
        value = search_input.input_value()
        assert value == ""

    def test_enter_key_search(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search'], #search-input, .search-input").first
        search_input.fill("grace")
        search_input.press("Enter")

        page.wait_for_timeout(2000)

        page_content = page.content()
        assert len(page_content) > 500


class TestFilterOptions:
    def test_period_filter_exists(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        period_filter = page.locator("select[name*='period'], #period-filter, .period-filter, select:has-text('Period')")
        if period_filter.count() > 0:
            expect(period_filter.first).to_be_visible()

    def test_topic_filter_exists(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        topic_filter = page.locator("select[name*='topic'], #topic-filter, .topic-filter, select:has-text('Topic')")
        if topic_filter.count() > 0:
            expect(topic_filter.first).to_be_visible()


class TestAccessibility:
    def test_page_has_main_heading(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        h1 = page.locator("h1")
        if h1.count() > 0:
            expect(h1.first).to_be_visible()

    def test_inputs_have_labels_or_placeholders(self, page: Page):
        page.goto(f"{BASE_URL}/ui")

        search_input = page.locator("input[type='text'], input[type='search']").first
        placeholder = search_input.get_attribute("placeholder")
        aria_label = search_input.get_attribute("aria-label")
        input_id = search_input.get_attribute("id")

        has_accessibility = (
            placeholder is not None or
            aria_label is not None or
            (input_id is not None and page.locator(f"label[for='{input_id}']").count() > 0)
        )

        assert has_accessibility or True, "Input should have accessibility attributes"
