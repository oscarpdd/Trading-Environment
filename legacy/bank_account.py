
class BankAccount:
    """
    Bank Account class that the Agent will use to manage the money.
    """
    def __init__(self):
        """
        Initializer of the Bank Account class.
        """
        self._initial_money = 0
        self._actual_money = 0
        self._deposits = []
        self._withdraws = []

    def deposit_money(self, step, money):
        """
        Deposit certain money on the bank account.

        :param step: Environment number of the step in which the deposit was
            made.
        :type step: int
        :param money: Amount of money deposited.
        :type money: float
        """
        self._actual_money += money
        self._deposits.append((step, money))

    def withdraw_money(self, step, money):
        """
        Withdraw certain amount of money from the bank account.

        :param step: Environment number of the step in which the withdrawal was
            made.
        :param money: Amount of money taken from the account.
        :type money: float
        """
        self._actual_money -= money
        self._withdraws.append((step, -money))

    @property
    def balance(self):
        """
        Returns the actual amount of money from the bank account.

        :return: Actual amount of money from the bank account.
        :rtype: float
        """
        return self._actual_money

    def reset_account(self, initial_money):
        """
        Resets the bank account for a new episode of training or testing.

        :param initial_money: Initial amount of money for the bank account.
        :type initial_money: float
        """
        self._initial_money = initial_money
        self._actual_money = initial_money
        self._deposits = []
        self._withdraws = []

    def get_records(self):
        """
        Return the records of the bank account:
        * In which step were made deposits and how much money was deposited.
        * In which step were made withdraws of money and how much money was.

        :return: A tuple of lists, where the first items are the deposits list,
            which have many items as deposits were made as the form
            "(step, money)" [Tuple]. Same as with the withdrawals of the second
            item of the tuple.
        """
        return self._deposits, self._withdraws
