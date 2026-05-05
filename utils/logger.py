import datetime


def now():
    """Returns the current timestamp in a readable format."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def format_price(amount, decimals=True):
    """Formats a numeric value as a currency string."""
    if decimals:
        return f"${amount:,.2f}"
    else:
        return f"${int(amount):,}"
