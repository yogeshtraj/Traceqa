"""Replay one shopping task against the bundled storefront in real Chromium."""
import asyncio
import unittest
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from unittest.mock import patch

import httpx

from backend.app import app
from backend.browser import BrowserRunner
from backend.config import ROOT, RUNS_DIR
from backend.ai_providers import ai_provider_manager

GOAL = "Find a blue running shoe under $100 and add it to the cart."


def choose_demo_action(goal, screenshot, ui_map, ax_tree, history, path_hint):
    """Drive only the known demo. TraceQA still handles validation and execution."""
    controls = {element["text"]: element["id"] for element in ui_map}
    if "Proceed to Checkout" in controls:
        decision = {"action": "finish", "rationale": "The cart drawer is open."}
    elif "Continue Shopping" in controls:
        decision = {"action": "click", "element_id": controls["Continue Shopping"],
                    "rationale": "Dismiss the promotional dialog."}
    elif not any(step["action"] == "type" for step in history):
        search = next(e for e in ui_map if e["aria_label"] == "Search footwear products")
        decision = {"action": "type", "element_id": search["id"], "text": "Aero Blue Runner",
                    "expected_result": "Enter to show matches.", "rationale": "Search for the blue runner."}
    else:
        matches = [e for e in ui_map if e["text"] == "Add to cart"]
        if len(matches) != 1:
            raise AssertionError(f"Expected a single search result, found {len(matches)} cart buttons")
        decision = {"action": "click", "element_id": matches[0]["id"],
                    "rationale": "Add the single matching shoe to the cart."}
    return decision, "scripted-demo"


class BlueShoeWalkthrough(unittest.IsolatedAsyncioTestCase):
    async def test_cart_and_audit_report(self):
        handler = partial(SimpleHTTPRequestHandler, directory=str(ROOT / "demo"))
        store = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.addCleanup(store.server_close)
        thread = Thread(target=store.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(store.shutdown)

        target = f"http://127.0.0.1:{store.server_port}/"
        audit = ({"findings": [], "summary": "Scripted blue-shoe walkthrough with browser-measured findings."},
                 "scripted-demo")
        # Observe the same page the agent drives, before its browser is closed.
        # The browser's flattened accessibility tree does not preserve drawer ancestry.
        cart_snapshots = []
        observe = BrowserRunner.observe

        async def observe_with_cart(browser, step):
            observation = await observe(browser, step)
            cart = browser.page.locator("#drawer #cartContent")
            if await cart.is_visible():
                cart_snapshots.append((await cart.inner_text()).splitlines())
            return observation

        with (
            patch.object(ai_provider_manager, "decide_action", side_effect=choose_demo_action),
            patch.object(ai_provider_manager, "audit_run", return_value=audit),
            patch.object(BrowserRunner, "observe", observe_with_cart),
        ):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://traceqa") as client:
                created = await client.post("/api/runs", json={"goal": GOAL, "target_url": target, "max_steps": 8})
                created.raise_for_status()
                run_id = created.json()["id"]
                run_path = f"/api/runs/{run_id}"
                # A finished audit can still have missed its goal.
                for _ in range(240):
                    state = (await client.get(run_path)).raise_for_status().json()
                    if state["status"] in {"completed", "failed"}:
                        break
                    await asyncio.sleep(0.25)
                self.assertEqual(state["status"], "completed", state.get("error") or state["status"])
                self.assertTrue(state["goal_completed"])

                self.assertTrue(cart_snapshots, "The cart contents never became visible")
                self.assertEqual(cart_snapshots[-1], ["Aero Blue Runner", "Running · Blue", "$89"])

                report = (await client.get(run_path + "/report.json")).raise_for_status().json()
                self.assertEqual(report["goal"], GOAL)
                self.assertTrue(report["metrics"]["goal_completed"])
                self.assertEqual(report["trajectory"][-1]["action"], "finish")
                self.assertTrue(all(step["action_result"]["ok"] for step in report["trajectory"]))
                self.assertTrue(any(issue["source"] == "heuristic" for issue in report["issues"]))
                html = (await client.get(state["report_url"])).raise_for_status().text
                for step in report["trajectory"]:
                    image = f"step_{step['step']:03d}.png"
                    self.assertIn(image, html)
                    response = await client.get(f"/artifacts/{run_id}/{image}")
                    self.assertTrue(response.raise_for_status().content.startswith(b"\x89PNG\r\n\x1a\n"))
                print("Verified cart: Aero Blue Runner | Running · Blue | $89")
                for issue in report["issues"]:
                    print(f"Finding: {issue['title']} — {issue['evidence']}")
                print("Open", RUNS_DIR / run_id / "report.html")
