"""Restore the original training-time command reversal for comparison."""
_base_ = './echop.py'
model = dict(echo_mode='archive')
work_dir = 'work_dirs/echop_archive'
