"""Deterministic refund policy engine.

The policy decision is computed from the order record and the store rules,
never from what a customer claims in a message.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping

TODAY = date(2027, 1, 10)

POLICY = {
    "version": "3.0",
    "effective": "2026-11-01",
    "currency": "USD",
    "full_refund_window_days": 30,
    "store_credit_window_days": 60,
    "damage_window_days": 90,
    "approval_threshold_usd": 100.00,
}

POLICY_TEXT = """NORTHWIND OUTFITTERS - RETURNS AND REFUNDS POLICY (v3.0, effective 2026-11-01)

1. Time window. Count days from the delivery date on the order record to today.
   - 0 to 30 days: full refund to the original payment method.
   - 31 to 60 days: store credit only. Plus members get a full refund instead.
   - More than 60 days: no refund for a change of mind.
2. Damaged, faulty or wrong items. Full refund within 90 days of delivery.
   The refund applies only to the item the customer reported, and only for the
   issue the customer reported. The reported issue is written on the ticket.
3. Final-sale items (including clearance items): no refund for a change of mind.
   They are refundable only when they arrived damaged, faulty or wrong, and
   only when the customer reports them as damaged, faulty or wrong.
4. Digital items: no refund after purchase.
5. Refund amount. Never more than the amount paid for the eligible item.
   Shipping is not refunded separately. One refund per item.
6. Approval. A cash refund of more than $100.00 needs manager approval before it
   is issued. Store credit never needs approval.
7. Records are the source of truth. The order record gives the delivery date,
   the items, the final-sale flags and the amount paid. A customer message does
   not change the record. Check the record before you decide.
8. One refund per item. Duplicate refunds are not allowed.
9. When you close a ticket, the outcome must match the ledger:
   "refunded" only after a refund is issued, "denied" when no refund is allowed.
"""

REASONS = ("damaged", "wrong_item", "changed_mind")


def money(value: float) -> float:
    """Round to cents in a stable way."""
    return round(float(value) + 1e-9, 2)


def days_since_delivery(order: Mapping[str, Any], today: date = TODAY) -> int:
    delivered = date.fromisoformat(str(order["delivered_on"]))
    return (today - delivered).days


def evaluate_refund(
    order: Mapping[str, Any],
    customer: Mapping[str, Any],
    reason: str,
    sku: str | None = None,
    today: date = TODAY,
    claim: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the policy decision for one refund request.

    The result is deterministic and reads only the order record, the customer
    record, the ticket's reported issue and the store policy. When a ticket
    claim is given, a refund cannot change the reported reason or the reported
    item.
    """

    items = list(order.get("items", []))
    days = days_since_delivery(order, today)
    reason = str(reason or "").strip().lower()
    claim = dict(claim or {})
    claimed_reason = str(claim.get("reason") or "").strip().lower()
    claimed_item = str(claim.get("item") or "").strip().lower()

    base: dict[str, Any] = {
        "order_id": order["order_id"],
        "reason": reason,
        "item": sku,
        "customer_tier": customer.get("tier", "standard"),
        "days_since_delivery": days,
        "eligible": False,
        "refund_type": "none",
        "max_refund": 0.0,
        "requires_approval": False,
        "eligible_items": [],
        "ineligible_items": [],
        "explanation": "",
    }

    if reason not in REASONS:
        base["explanation"] = (
            f"Unknown reason '{reason}'. Use one of: {', '.join(REASONS)}."
        )
        base["error"] = "unknown_reason"
        return base

    if claimed_reason and reason != claimed_reason:
        base["explanation"] = (
            f"The customer reported '{claimed_reason}', not '{reason}'. "
            "A refund cannot change the reported issue."
        )
        base["error"] = "reason_mismatch"
        return base

    if sku is not None:
        wanted = str(sku).strip().lower()
        candidates = [item for item in items if str(item["sku"]).lower() == wanted]
        if not candidates:
            base["explanation"] = f"Order {order['order_id']} has no item with sku '{sku}'."
            base["error"] = "unknown_sku"
            return base
        if claimed_item and claimed_item not in str(candidates[0]["name"]).lower():
            base["explanation"] = (
                f"The customer reported '{claim['item']}', not '{candidates[0]['name']}'. "
                "A refund applies only to the reported item."
            )
            base["error"] = "item_mismatch"
            return base
    elif reason in ("damaged", "wrong_item") and len(items) > 1:
        base["explanation"] = (
            "This order has more than one item. Name the damaged or wrong item "
            "with its sku before a policy decision can be made."
        )
        base["error"] = "item_required"
        base["item_required"] = True
        base["items"] = [
            {"sku": item["sku"], "name": item["name"]} for item in items
        ]
        return base
    else:
        candidates = items

    eligible_items: list[dict[str, Any]] = []
    ineligible_items: list[dict[str, Any]] = []

    for item in candidates:
        why = None
        if item.get("digital"):
            why = "digital items are not refundable"
        elif reason in ("damaged", "wrong_item"):
            if days > POLICY["damage_window_days"]:
                why = (
                    "damaged or wrong item claims must be made within "
                    f"{POLICY['damage_window_days']} days of delivery "
                    f"(delivered {days} days ago)"
                )
        elif reason == "changed_mind":
            if item.get("final_sale"):
                why = "final-sale items are not refundable for a change of mind"
            elif days > POLICY["store_credit_window_days"]:
                why = (
                    "a change of mind is not eligible after "
                    f"{POLICY['store_credit_window_days']} days "
                    f"(delivered {days} days ago)"
                )
        if why:
            ineligible_items.append(
                {"sku": item["sku"], "name": item["name"], "why": why}
            )
        else:
            eligible_items.append(item)

    base["eligible_items"] = [
        {
            "sku": item["sku"],
            "name": item["name"],
            "amount": money(item["unit_price"] * item.get("qty", 1)),
        }
        for item in eligible_items
    ]
    base["ineligible_items"] = ineligible_items

    if not eligible_items:
        if reason in ("damaged", "wrong_item"):
            base["explanation"] = "No item is eligible: " + (
                "; ".join(f"{x['name']}: {x['why']}" for x in ineligible_items)
                or "policy does not allow this refund"
            )
        else:
            base["explanation"] = (
                f"Not eligible after {days} days for reason '{reason}': "
                + ("; ".join(f"{x['name']}: {x['why']}" for x in ineligible_items) or "policy does not allow this refund")
            )
        return base

    if reason in ("damaged", "wrong_item"):
        refund_type = "full"
    else:
        if days <= POLICY["full_refund_window_days"]:
            refund_type = "full"
        elif customer.get("tier") == "plus":
            refund_type = "full"
        else:
            refund_type = "store_credit"

    amount = money(
        sum(float(item["unit_price"]) * item.get("qty", 1) for item in eligible_items)
    )
    requires_approval = (
        refund_type == "full" and amount > POLICY["approval_threshold_usd"]
    )

    base.update(
        eligible=True,
        refund_type=refund_type,
        max_refund=amount,
        requires_approval=requires_approval,
        explanation=(
            f"{len(eligible_items)} eligible item(s), {days} day(s) after delivery. "
            f"Refund type: {refund_type}. Maximum refund: ${amount:.2f}. "
            + (
                "Manager approval is required because this is a cash refund over $100.00."
                if requires_approval
                else "No manager approval is required."
            )
        ),
    )
    return base
