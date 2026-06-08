# src/utils/reward_calculator.py
"""
Reward calculator for Texas All or Nothing lottery predictions.
"""
# Texas All or Nothing prize structure
PRIZE_TABLE = {
    12: 250000,
    0: 250000,
    11: 500,
    1: 500,
    10: 50,
    2: 50,
    9: 10,
    3: 10,
    8: 2,
    4: 2,
}

def calculate_detailed_reward(prediction_tickets, true_draw):
    """
    Calculate detailed reward breakdown for 10 tickets.

    Args:
        prediction_tickets: List of 10 strings, each "1 2 3 ... 12"
        true_draw: String "1 2 3 ... 12"

    Returns:
        dict with detailed reward information
    """
    if not isinstance(true_draw, str):
        true_draw = str(true_draw)

    try:
        true_set = set(map(int, true_draw.split()))
    except (ValueError, AttributeError):
        # Handle invalid true_draw
        true_set = set()

    reward_breakdown = []
    total_prize = 0
    best_match = 0

    for i, ticket in enumerate(prediction_tickets):
        if not ticket or not isinstance(ticket, str) or not ticket.strip():
            reward_breakdown.append({
                'ticket_index': i,
                'matches': 0,
                'prize': 0,
                'ticket_type': 'invalid'
            })
            continue

        try:
            pred_set = set(map(int, ticket.split()))
        except ValueError:
            reward_breakdown.append({
                'ticket_index': i,
                'matches': 0,
                'prize': 0,
                'ticket_type': 'invalid'
            })
            continue

        matches = len(pred_set & true_set)
        prize = PRIZE_TABLE.get(matches, 0)

        # Determine ticket type (all-match vs none-match)
        ticket_type = 'all_match' if i < 5 else 'none_match'

        reward_breakdown.append({
            'ticket_index': i,
            'matches': matches,
            'prize': prize,
            'ticket_type': ticket_type
        })

        total_prize += prize
        best_match = max(best_match, matches)

    net_gain = total_prize - 20  # 10 tickets @ $2 each

    return {
        'total_prize': total_prize,
        'net_gain': net_gain,
        'best_match': best_match,
        'reward_breakdown': reward_breakdown,
        'prize_categories': {
            'jackpot_250k': sum(1 for r in reward_breakdown if r['prize'] == 250000),
            'prize_500': sum(1 for r in reward_breakdown if r['prize'] == 500),
            'prize_50': sum(1 for r in reward_breakdown if r['prize'] == 50),
            'prize_10': sum(1 for r in reward_breakdown if r['prize'] == 10),
            'prize_2': sum(1 for r in reward_breakdown if r['prize'] == 2),
            'no_prize': sum(1 for r in reward_breakdown if r['prize'] == 0)
        }
    }


def get_prize_amount(matches):
    """Get prize amount for a given number of matches."""
    return PRIZE_TABLE.get(matches, 0)


def validate_ticket_format(ticket_str):
    """Validate that a ticket string is properly formatted."""
    if not isinstance(ticket_str, str) or not ticket_str.strip():
        return False

    try:
        numbers = list(map(int, ticket_str.split()))
        if len(numbers) != 12:
            return False
        if not all(1 <= num <= 24 for num in numbers):
            return False
        if len(set(numbers)) != 12:  # No duplicates
            return False
        return True
    except ValueError:
        return False