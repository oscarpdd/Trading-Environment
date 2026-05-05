class BankAccount:
    def __init__(self, initial_money=0):
        self.initial_money = initial_money
        self.balance = initial_money
        self.history = []

    def reset_account(self, initial_money=None):
        if initial_money is not None: self.initial_money = initial_money
        self.balance = self.initial_money
        self.history = []

    def deposit_money(self, step, money):
        self.balance += money
        self.history.append({'step': step, 'type': 'deposit', 'amount': money, 'balance': self.balance})

    def withdraw_money(self, step, money):
        if self.balance >= money:
            self.balance -= money
            self.history.append({'step': step, 'type': 'withdraw', 'amount': money, 'balance': self.balance})
            return True
        return False
