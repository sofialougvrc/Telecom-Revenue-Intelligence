display(HTML('<style>table{font-size:12px}img{max-width:100%}</style>'+pilot))
show_table(pd.DataFrame(power),'Four-arm power: hypothetical assumptions, not confirmed requirements',True)
show_table(pd.DataFrame(pilot_complete),'Research budget completeness — not a value of information')
show_stage(DIAGNOSTIC, 'Diagnostic-first recovery evidence')
