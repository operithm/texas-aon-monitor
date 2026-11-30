# src/utils/reward_calculator.py
"""Prize calculation for Texas All or Nothing (supports 10 or 20 tickets)."""

PRIZE_TABLE = {12: 250000, 0: 250000, 11: 500, 1: 500, 10: 50, 2: 50,
               9: 10, 3: 10, 8: 2, 4: 2}


def calculate_detailed_reward(prediction_tickets, true_draw, n_in=None, ticket_price=2):
    if not isinstance(true_draw, str):
        true_draw = str(true_draw)
    try:
        true_set = set(map(int, true_draw.split()))
    except (ValueError, AttributeError):
        true_set = set()

    n_tickets = len(prediction_tickets)
    if n_in is None:
        n_in = n_tickets // 2

    breakdown, total_prize, best_match = [], 0, 0
    for i, ticket in enumerate(prediction_tickets):
        ttype = "all_match" if i < n_in else "none_match"
        if not ticket or not isinstance(ticket, str) or not ticket.strip():
            breakdown.append({"ticket_index": i, "matches": 0, "prize": 0, "ticket_type": "invalid"})
            continue
        try:
            pred_set = set(map(int, ticket.split()))
        except ValueError:
            breakdown.append({"ticket_index": i, "matches": 0, "prize": 0, "ticket_type": "invalid"})
            continue
        matches = len(pred_set & true_set)
        prize = PRIZE_TABLE.get(matches, 0)
        breakdown.append({"ticket_index": i, "matches": matches, "prize": prize, "ticket_type": ttype})
        total_prize += prize
        best_match = max(best_match, matches)

    cost = n_tickets * ticket_price
    return {"total_prize": total_prize, "net_gain": total_prize - cost,
            "best_match": best_match, "reward_breakdown": breakdown,
            "prize_categories": {
                "jackpot_250k": sum(1 for r in breakdown if r["prize"] == 250000),
                "prize_500": sum(1 for r in breakdown if r["prize"] == 500),
                "prize_50": sum(1 for r in breakdown if r["prize"] == 50),
                "prize_10": sum(1 for r in breakdown if r["prize"] == 10),
                "prize_2": sum(1 for r in breakdown if r["prize"] == 2),
                "no_prize": sum(1 for r in breakdown if r["prize"] == 0)}}


def get_prize_amount(matches):
    return PRIZE_TABLE.get(matches, 0)


def validate_ticket_format(ticket_str):
    if not isinstance(ticket_str, str) or not ticket_str.strip():
        return False
    try:
        nums = list(map(int, ticket_str.split()))
    except ValueError:
        return False
    return (len(nums) == 12 and all(1 <= n <= 24 for n in nums) and len(set(nums)) == 12)
