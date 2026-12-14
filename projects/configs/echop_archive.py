"""Legacy training settings for comparison only.

With the standard loader, the legacy reverse lookup selects branch 0.
At scene starts the legacy history padding can reuse the future target.
Use echop.py for new runs.
"""
_base_ = './echop.py'
model = dict(echo_mode='archive')
data = dict(train=dict(history_padding='archive'))
work_dir = 'work_dirs/echop_archive'
