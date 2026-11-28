display(audit)
show_table(pd.read_csv(AUDIT/'data_dictionary.csv'),'Structured 100-variable dictionary')
show_stage(AUDIT, 'Source audit')
