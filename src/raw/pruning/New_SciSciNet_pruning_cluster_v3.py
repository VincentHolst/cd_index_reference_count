"""Targeted pruning experiment for the CD index (Fig. 1C-D, Figs. S5-S7).

For every focal paper with more than --levels and at most --max-references
references (3 to 50 by default) and at least one forward citation in the window,
the script removes the citation to each reference in turn and keeps the removal
that changes the CD index most in absolute value. This is repeated for each
level on the pruned network. It also records the mean and the sum of squared
differences of the CD index over all single-reference removals.

Dates are truncated to months, and the network starts in 1900.
"""
import argparse
from pathlib import Path

import pandas as pd 
import numpy as np

from scipy.sparse import coo_matrix, csc_matrix , csr_matrix
import gc

from joblib import Parallel, delayed

#Function to execute memory intensive matrix multiplication stepwise
def dot_multiply_sum(A,B,C, stepsize=10000):
    """ Stepwise calculation of two row sums from A.dot(B).multiply(C) for sparse matrices A,B,C
    Args:
    A (scipy sparse csr-matrix): Sparse matrix A of size nxl
    B (scipy sparse csc-matrix): Sparse matrix B of size lxm
    C (scipy sparse csr-matrix): Sparse matrix C of size nxm
    stepsize (int): Parameter to execute a memory intensive matrix multiplication stepwise
    Returns: 
    ABC_sum (numpy array): Row sums of A.dot(B).multiply(C) (after setting A.dot(B).data[:]=1) 
    AB_sum (numpy array): Row sums of A.dot(B) (after setting A.dot(B).data[:]=1) """

    AB=A[0:stepsize, :].dot(B)

    AB=coo_matrix(AB)

    AB.data[:]=1
    AB_sum=np.array(AB.sum(axis=1)).flatten()

    AB=AB.multiply(C[0:stepsize, :])
    ABC_sum=np.array(AB.sum(axis=1)).flatten()

    for k in range(stepsize, A.shape[0], stepsize):
        AB=A[k:k+stepsize, :].dot(B) #overwrite AB to save memory 

        AB=coo_matrix(AB)
        AB.data[:]=1
        AB_sum=np.concatenate((AB_sum, np.array(AB.sum(axis=1)).flatten()))

        #last entry doesn't cause overflow even if it exceeds size of the matrix 
        AB=AB.multiply(C[k:k+stepsize, :])
        ABC_sum=np.concatenate((ABC_sum, np.array(AB.sum(axis=1)).flatten()))   

    return ABC_sum, AB_sum

def CD_t_memory_datetime_3(A, x, date, t, stepsize=100000, return_indices=False): 
    """ Calculate the CD_t=(N_F-N_B)/(N_F+N_B+N_R) index of papers released on a given date
    Note: Papers who make zero references but are cited at least once have a CD index of 1
    Papers who receive zero citations but make references that are cited at least once have a CD index of 0
    Args: 
    A (scipy sparse csr-matrix): Sparse adjacency matrix of citation graph
    x (numpy array): Node features which store the publication date of a given paper in datetime64 (D, M or Y format)
    date (np.datetime64): Calculate CD index for papers released in that date (D, M or Y format)
    t (int): Indicates until what year forward citations should be considered
    stepsize(int): parameter to execute a memory intensive matrix multiplication stepwise
    return_indices (bool): If True return the indices of papers published on date, between (date, date + t years] and strictly before 
    date, also return N_F, N_B, N_R; default is False
    Returns: 
    indices_date (numpy array): Indices of papers published on date 
    CD (numpy array): CD_t index of papers published on date
    """
    
    #1st step: Calculate papers published in the years of interest
    #Papers published on date  
    indices_date=np.where(x == date)[0]
    
    #Progress output
    print(date)

    #Extract the format of the date
    date_format=str(date.dtype)[-2]
    #Papers published between (date, date + t years]
    if date_format=='D':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(int(365.25*t),'D')))[0]
    elif date_format=='M':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(int(12*t),'M')))[0]
    elif date_format=='Y':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(t,'Y')))[0]
    else:
        return print('Date format not supported')

    #Papers published before date 
    indices_before_date=np.where(x < date)[0]

    #2nd step: Calculate N_F+N_B, i.e. the number of forward citations, and the number of references (to papers published before date)
    
    N_F_plus_N_B=A[indices_date_t, :].sum(axis=0)
    N_F_plus_N_B=np.array(N_F_plus_N_B).flatten()[indices_date]

    references=A[:, indices_before_date].sum(axis=1)
    references=np.array(references).flatten()[indices_date]

    #3rd step: Calculate N_B and N_B+N_R  

    N_B, N_B_plus_N_R=dot_multiply_sum(A[indices_date, :][:, indices_before_date],
                                       A[indices_date_t, :][:, indices_before_date].transpose(),
                                       (csc_matrix(A[indices_date_t, :])[:,indices_date]).transpose(),
                                       stepsize=stepsize)

    #4th step: Calculate the various disruption indices of all papers published on date

    N_F=N_F_plus_N_B-N_B

    N_R=N_B_plus_N_R-N_B

    N_F_plus_N_B_plus_N_R=N_F+N_B_plus_N_R
    
    CD=np.divide(
            N_F-N_B, 
            N_F_plus_N_B_plus_N_R,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R!=0  
            )
                
    if return_indices:
        return indices_date, indices_date_t, indices_before_date, CD, N_F, N_B, N_R

    else:
        return indices_date, CD
    
def CD_t_memory_datetime_pruning_2(A, indices_date, indices_date_t, indices_before_date, stepsize=100000): 
    """ Calculate the CD_t=(N_F-N_B)/(N_F+N_B+N_R) index of papers released on a given date
    Note: Papers who make zero references but are cited at least once have a CD index of 1
    Papers who receive zero citations but make references that are cited at least once have a CD index of 0
    Args: 
    A (scipy sparse csr-matrix): Sparse adjacency matrix of citation graph
    x (numpy array): Node features which store the publication date of a given paper in datetime64 (D, M or Y format)
    date (np.datetime64): Calculate CD index for papers released in that date (D, M or Y format)
    t (int): Indicates until what year forward citations should be considered
    stepsize(int): parameter to execute a memory intensive matrix multiplication stepwise
    return_indices (bool): If True return the indices of papers published on date, between (date, date + t years] and strictly before 
    date, also return N_F, N_B, N_R; default is False
    Returns: 
    indices_date (numpy array): Indices of papers published on date 
    CD (numpy array): CD_t index of papers published on date
    """

    #2nd step: Calculate N_F+N_B, i.e. the number of forward citations, and the number of references (to papers published before date)
    
    N_F_plus_N_B=A[indices_date_t, :].sum(axis=0)
    N_F_plus_N_B=np.array(N_F_plus_N_B).flatten()[indices_date]

    references=A[:, indices_before_date].sum(axis=1)
    references=np.array(references).flatten()[indices_date]

    #3rd step: Calculate N_B and N_B+N_R  

    N_B, N_B_plus_N_R=dot_multiply_sum(A[indices_date, :][:, indices_before_date],
                                        A[indices_date_t, :][:, indices_before_date].transpose(),
                                        (csc_matrix(A[indices_date_t, :])[:,indices_date]).transpose(),
                                        stepsize=stepsize)

    #4th step: Calculate the various disruption indices of all papers published on date

    N_F=N_F_plus_N_B-N_B

    N_R=N_B_plus_N_R-N_B

    N_F_plus_N_B_plus_N_R=N_F+N_B_plus_N_R
    
    CD=np.divide(
            N_F-N_B, 
            N_F_plus_N_B_plus_N_R,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R!=0  
            )
                
    return CD, N_F, N_B, N_R

def targeted_pruning_2(A, x, date, t, papers, STEPSIZE=100000, max_references=50, levels=1):
    """ Function to calculate the CD index of papers published on a given date and the pruned version which 
    corresponds to targeted cutting the citation to one reference which causes the biggest absolute change in CD
    In each iteration, only the CD indices of papers affected by the pruning are recomputed.
    Args:
    A (scipy sparse csr-matrix): Sparse adjacency matrix of citation graph, given the used date format, make sure all citations 
    go strictly back in time, that is if A --> B, then x[A] > x[B] 
    x (numpy array): Node features which store the publication date of a given paper in datetime64 (D, M or Y format)
    date (np.datetime64): Calculate the disruption indices for papers released in that date (D, M or Y format)
    t (int): Indicates until what year forward citations should be considered
    papers (numpy array): Array of paper IDs for the whole citation network
    STEPSIZE (int): parameter to execute a memory intensive matrix multiplication stepwise, default is 100000
    max_references (int): Number of references until which the targeted pruning is executed, default is 50. 
    Choose such that most datapoints are included.
    levels (int): Number of levels to prune, default is 1
    Returns:
    cd_df (pandas dataframe): Dataframe with the CD index and the pruned CD index for all papers published on date
    with at least 1+levels reference and one forward citation
    """
    
    #Calculate the CD index for all papers published on date without pruning and get their indices,
    #also extract N_F, N_B and N_R for calculating the effect of adding an edge between citations and references
    indices, indices_t, indices_before, CD, N_F, N_B, N_R =CD_t_memory_datetime_3(
                                                                                A, 
                                                                                x, 
                                                                                date, 
                                                                                t, 
                                                                                stepsize=STEPSIZE, 
                                                                                return_indices=True
                                                                                )  
    
    #Extract the paper_ids corresponding to indices 
    paper_id=papers[indices]

    #Extract the publication date of the papers published on date
    publication_date=x[indices]

    #Create mask of indices_t and indices_before to only prune edges which correspond to allowed forward citations and references
    indices_t_mask = np.zeros(A.shape[0], dtype=bool)
    indices_t_mask[indices_t] = True

    indices_before_mask = np.zeros(A.shape[0], dtype=bool)
    indices_before_mask[indices_before] = True

    #Calculate the references for the papers published on date
    #Note: this could include papers published after date, we filter them out 
    references=np.array(A[indices,:][:,indices_before].sum(axis=1)).flatten()

    #Calculate the forward citations for the papers published on date
    #Note: this could include papers published before date, we filter them out
    forward_citations=np.array(A[:,indices][indices_t,:].sum(axis=0)).flatten()

    #Set up a pandas dataframe with the indices, CD index, references and forward citations
    cd_data={
        'paper_id': paper_id,
        'indices': indices,
        'publication_date': publication_date,
        'references': references,
        'forward_citations_t': forward_citations,
        'cd_5_level0': CD,
        'cd_5_mean': np.zeros(indices.shape[0], dtype=float),
        'cd_5_sum_squared_differences': np.zeros(indices.shape[0], dtype=float), #Sum of squared differences to compute mean and standard deviation
        'cd_5_swap_sign': np.zeros(indices.shape[0], dtype=int), #Indicate if the CD index changes sign after pruning, calculated across all levels
        'total_iterations': np.zeros(indices.shape[0], dtype=int), #Total number of iterations to compute mean and sum of squared differences over all levels and iterations
        'N_F_level0': N_F,
        'N_B_level0': N_B,
        'N_R_level0': N_R
        }

    cd_df=pd.DataFrame(data=cd_data)

    #Only papers with at least 1+levels references, one forward citation within t years (so their CD indices are defined)
    #Also only papers with at most max_references references are considered

    mask1=cd_df.references>levels
    mask2=cd_df.forward_citations_t>=1
    mask3=cd_df.references<=max_references

    cd_df=cd_df[mask1&mask2&mask3]
    cd_df.reset_index(drop=True, inplace=True)

    #Get the indices of the papers published on date with well defined CD index and more than zero references
    indices=cd_df.indices.values

    ### TARGETED REMOVAL OF ONE EDGE TO A REFERENCE

    for level in range(1, levels+1):
        #Accept the first valid candidate, including zero change; keep the first on later ties.
        difference=np.full(indices.shape[0], -np.inf)
    
        #Set up a dataframe to store the pruned CD indices with the values of the previous level
        cd_df_pruned={
                    'references_counter_level'+str(level): cd_df.references.values-level+1,
                    'pruned_index_level'+str(level): np.zeros(indices.shape[0], dtype=np.int32), #indicate the pruned reference 
                    'cd_5_level'+str(level): cd_df['cd_5_level'+str(level-1)].values,
                    'N_F_level'+str(level): cd_df['N_F_level'+str(level-1)].values,
                    'N_B_level'+str(level): cd_df['N_B_level'+str(level-1)].values,
                    'N_R_level'+str(level): cd_df['N_R_level'+str(level-1)].values,
                    'cd_5_mean_level'+str(level): np.zeros(indices.shape[0], dtype=float), #mean CD index after pruning
                    'cd_5_sum_squared_differences_level'+str(level): np.zeros(indices.shape[0], dtype=float), #sum of squared differences to compute mean and standard deviation
                    'cd_5_swap_sign_level'+str(level): np.zeros(indices.shape[0], dtype=int) #Indicate if the CD index changes sign after pruning
                    }
            
        cd_df_pruned=pd.DataFrame(data=cd_df_pruned)

        #Add the new columns to the dataframe
        cd_df=pd.concat([cd_df, cd_df_pruned], axis=1)

        for iteration in range(max_references-level+1):
            #Create a copy of the adjacency matrix A to prune it 
            B=A.copy()

            #If the level is greater than 1, we need to prune the reference which caused the biggest absolute change in CD index
            #before we can prune the reference which caused the second biggest absolute change in CD index etc. 
            if level>1:
                #loop over all previous levels 
                for previous_level in range(1, level):
                    for index in range(len(indices)): 
                        #Extract the corresponding paper
                        index_ref=indices[index]
                        #Find the respective non-zero entries of the corresponding row, but only search within papers published before date 
                        index_col=B[index_ref,:].nonzero()[1]
                        #Extract the reference which caused the biggest absolute change in CD index in the previous iteration
                        previous_index=cd_df.loc[index, 'pruned_index_level'+str(previous_level)]
                        index_col=index_col[previous_index]
                        #Set the corresponding row entry to zero
                        B[index_ref,index_col]=0

            #Mask to filter for papers which are affected by this iteration of pruning
            #We use it below to calculate the mean pruned indices for the papers which are affected by this iteration of pruning
            ref_mask=cd_df['references_counter_level'+str(level)]>0        
            cd_df.loc[ref_mask,'total_iterations']+=1
            
            for index, ref_number in enumerate(cd_df['references_counter_level'+str(level)]):
                if ref_number>0:
                    #Extract the corresponding paper
                    index_ref=indices[index]
                    #Find the respective non-zero entry of the corresponding row, but only search within papers published before date 
                    index_col=B[index_ref,:].nonzero()[1]
                    index_col=index_col[iteration]
                    #Set the corresponding row entry to zero
                    B[index_ref,index_col]=0
                    #Subtract one from the reference number for next iteration
                    cd_df.loc[index, 'references_counter_level'+str(level)]-=1
            
            #Calculate the CD index for all papers published on date with the pruned adjacency matrix B
            CD_new, N_F_new, N_B_new, N_R_new=CD_t_memory_datetime_pruning_2(
                                                                    csr_matrix(B), 
                                                                    indices[ref_mask], 
                                                                    indices_t, 
                                                                    indices_before, 
                                                                    stepsize=STEPSIZE
                                                                    )

            ### STEP 1

            #Calculate the difference between the new CD index and the CD index from the previous level
            difference_new=abs(cd_df.loc[ref_mask,'cd_5_level'+str(level-1)].values-CD_new)
            
            #Calculate the positions for the new difference is bigger than the old difference
            mask=difference_new>difference[ref_mask]

            #Identify the indices which are affected by this iteration of pruning
            affected_indices=np.where(ref_mask)[0][mask]

            #Replace the entries in the difference array with the new ones 
            difference[affected_indices]=difference_new[mask]

            #Replace the pruned_index with the new index
            cd_df.loc[affected_indices, 'pruned_index_level'+str(level)]=iteration 

            #Replace the CD_pruned values in the dataframe with the new CD values
            cd_df.loc[affected_indices, 'cd_5_level'+str(level)]=CD_new[mask]

            #Replace the N_F_pruned values in the dataframe with the new N_F values
            cd_df.loc[affected_indices, 'N_F_level'+str(level)]=N_F_new[mask]

            #Replace the N_B_pruned values in the dataframe with the new N_B values
            cd_df.loc[affected_indices, 'N_B_level'+str(level)]=N_B_new[mask]

            #Replace the N_R_pruned values in the dataframe with the new N_R values
            cd_df.loc[affected_indices, 'N_R_level'+str(level)]=N_R_new[mask]
    
            #Calculate the mean CD_pruned_ref index, we use ref_mask defined above to filter for papers which are affected by this iteration of pruning
            #The equation we use is the following: CD_pruned_ref_mean+=(CD_new-CD_pruned_ref_mean)/(iteration+1) and is commonly known 
            #for calculating the mean iteratively
            #We also compute the sum of squared differences for the mean iteratively 
            #See http://datagenetics.com/blog/november22017/index.html for the equations we used 
            old_difference_mean=CD_new-cd_df.loc[ref_mask, 'cd_5_mean_level'+str(level)].values
            cd_df.loc[ref_mask, 'cd_5_mean_level'+str(level)]+=old_difference_mean/(iteration+1)
            new_difference_mean=CD_new-cd_df.loc[ref_mask, 'cd_5_mean_level'+str(level)].values
            cd_df.loc[ref_mask, 'cd_5_sum_squared_differences_level'+str(level)]+=old_difference_mean*new_difference_mean

            #Also update the global mean and sum of squared differences
            old_difference_mean=CD_new-cd_df.loc[ref_mask,'cd_5_mean'].values
            cd_df.loc[ref_mask,'cd_5_mean']+=old_difference_mean/cd_df.loc[ref_mask,'total_iterations'].values 
            new_difference_mean=CD_new-cd_df.loc[ref_mask,'cd_5_mean'].values
            cd_df.loc[ref_mask,'cd_5_sum_squared_differences']+=old_difference_mean*new_difference_mean

            #Check if the CD index changes sign after pruning
            mask_sign=cd_df.loc[ref_mask,'cd_5_level'+str(level-1)].values*CD_new<0
            cd_df.loc[ref_mask, 'cd_5_swap_sign_level'+str(level)]+=mask_sign.astype(int)
            mask_sign=cd_df.loc[ref_mask,'cd_5_level'+str(0)].values*CD_new<0
            cd_df.loc[ref_mask, 'cd_5_swap_sign']+=mask_sign.astype(int)

    return cd_df

def parse_month(value):
    """Require a publication month written as YYYY-MM."""
    try:
        date = np.datetime64(value, "M")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected YYYY-MM.") from exc
    if len(value) != 7 or np.isnat(date) or str(date) != value:
        raise argparse.ArgumentTypeError("Expected YYYY-MM.")
    return date


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=parse_month, help="First focal month, inclusive (YYYY-MM).")
    parser.add_argument("--end", required=True, type=parse_month, help="Last focal month, inclusive (YYYY-MM).")
    parser.add_argument("--window-years", type=int, default=5,
                        help="Forward citation window in years; output columns keep the cd_5 prefix.")
    parser.add_argument("--network-end-year", type=int,
                        help="Last network year; keeps the cutoff of a larger batch when months are run separately.")
    parser.add_argument("--levels", type=int, default=2)
    parser.add_argument("--max-references", type=int, default=50)
    parser.add_argument("--workers", type=int, default=1, help="Joblib workers; match the cluster CPU/memory allocation.")
    parser.add_argument("--stepsize", type=int, default=100000, help="Rows per sparse multiplication block.")
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Folder with the SciSciNet arrays.")
    parser.add_argument("--output", type=Path, required=True, help="New raw CSV filename; existing files are not overwritten.")
    args = parser.parse_args(argv)
    if args.start > args.end:
        parser.error("--start must be no later than --end.")
    if args.start < np.datetime64("1900-01"):
        parser.error("--start must be in or after 1900, the network cutoff.")
    for name in ("window_years", "levels", "max_references", "workers", "stepsize"):
        if getattr(args, name) < 1:
            parser.error("--" + name.replace("_", "-") + " must be positive.")
    if args.max_references <= args.levels:
        parser.error("--max-references must exceed --levels.")
    required_end_year = int(str(args.end)[:4]) + args.window_years
    if args.network_end_year is not None and args.network_end_year < required_end_year:
        parser.error("--network-end-year must cover the complete requested citation window.")
    return args


def main(argv=None):
    args = parse_args(argv)
    input_dir = args.input_dir
    output = args.output
    partial = output.with_name(output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"Output or partial output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    t = args.window_years
    levels = args.levels
    max_references = args.max_references
    network_end_year = (args.network_end_year if args.network_end_year is not None
                        else int(str(args.end)[:4]) + t)
    print(f"Pruning: {args.start} to {args.end}; window={t}; levels={levels}; "
          f"max_references={max_references}; workers={args.workers}", flush=True)
    print(f"Input: {input_dir}; network years: 1900-{network_end_year}; output: {output}", flush=True)

    #Import SciSciNet data 

    #Load papers, publication date, rows and cols as numpy arrays

    papers = np.load(input_dir / "SciSciNet_node_list.npy")
    x=np.load(input_dir / "SciSciNet_publication_date_DAY.npy")
    year=np.load(input_dir / "SciSciNet_year.npy")
    rows = np.load(input_dir / "SciSciNet_adjacency_matrix_rows.npy")
    cols = np.load(input_dir / "SciSciNet_adjacency_matrix_cols.npy")
    doctype=np.load(input_dir / "SciSciNet_DocType.npy", allow_pickle=True)
    fieldname=np.load(input_dir / "SciSciNet_Field_Name.npy", allow_pickle=True)

    #Create a mask to subset to journal papers and exclude Art, History, and Philosophy, and not defined fields 
    mask1=doctype=='Journal'
    mask2=np.isin(fieldname, ['Art', 'History', 'Philosophy', 'Not defined'], invert=True)
    mask_journal=mask1 & mask2

    #Create sparse adjacency matrix of SciSciNet
    m=len(rows)
    n=len(x)
    A=coo_matrix((np.ones(m), (rows, cols)), shape=(n, n), dtype=np.int32)

    papers = papers[mask_journal]
    x = x[mask_journal]
    year=year[mask_journal]

    #Delete rows, cols
    del rows, cols, fieldname, doctype
    gc.collect()

    A=csr_matrix(A)
    A=A[mask_journal, :][:,mask_journal]
    A=coo_matrix(A)

    x = x.astype('datetime64[M]')

    # Keep a reference only if the cited paper was published in an earlier month.
    mask=x[A.row]-x[A.col]<=np.timedelta64(0,'M')
    A.data[mask]=0
    A.eliminate_zeros()

    #Keep papers published from 1900 to the end of the citation window.
    mask=(year>=1900) & (year<=network_end_year)
    A=csr_matrix(A)
    A=A[mask,:]
    A=A[:,mask]
    year=year[mask]
    x=x[mask]
    papers=papers[mask]

    #Find all publication months in the requested focal-paper range.
    mask=(x>=args.start) & (x<=args.end)
    y=x[mask]
    y=np.unique(y)

    if len(y)==0:
        raise ValueError("No publication months found in the requested date range.")

    result = Parallel(n_jobs = args.workers,verbose = 11)(delayed(targeted_pruning_2)(
                                    A[x <= date+np.timedelta64(int(12*t),'M'),:][:,x <= date+np.timedelta64(int(12*t),'M')],
                                    x[x <= date+np.timedelta64(int(12*t),'M')], 
                                    date, 
                                    t, 
                                    papers[x <= date+np.timedelta64(int(12*t),'M')], 
                                    STEPSIZE=args.stepsize, 
                                    max_references=max_references, 
                                    levels=levels
                                    ) for date in y) 

    result = pd.concat(result, axis=0, ignore_index=True)

    #Every eligible paper evaluates r, r-1, ... candidates over the requested levels.
    expected_iterations = levels * result["references"] - levels * (levels - 1) // 2
    if not np.array_equal(result["total_iterations"].to_numpy(), expected_iterations.to_numpy()):
        raise RuntimeError("Pruning candidate counts do not match the requested levels.")
    if not result["paper_id"].is_unique:
        raise RuntimeError("Duplicate paper IDs in the pruning output.")

    #A failed write leaves a .partial file, never a complete-looking result CSV.
    with partial.open("x") as handle:
        result.to_csv(handle, index=False)
    partial.replace(output)
    print(f"Wrote {len(result)} papers to {output}", flush=True)


if __name__ == "__main__":
    main()
