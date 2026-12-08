"""Compute the CD index and its variants for the journal papers in SciSciNet.

The network is restricted to journal papers, excluding Art, History, Philosophy
and papers without a field. Inputs are the SciSciNet arrays in DATA_PATH.

As written, the script computes the five-year index (CD5) at day resolution.
The other indices in the manuscript use the same code with these changes:
- CD10: t = 10; results kept for papers published 1930-2012.
- CDmax: t = 100, with dates truncated to months (x = x.astype('datetime64[M]')
  and the time masks in months); results for 1930-01 to 2017-12.
With month resolution, references_before gives the month-resolution
reference count.
"""
import pandas as pd 
import numpy as np

from scipy.sparse import coo_matrix, csc_matrix , csr_matrix
import gc

from joblib import Parallel, delayed
import os

#Folder with the SciSciNet arrays and name of the output file (written to the same folder)
DATA_PATH = "path/to/SciSciNet/"
OUTPUT_FILE = "SciSciNet_1930_2017_journal_excluding_art_history_philosophy_nan_v3.csv"

num_cores = len(os.sched_getaffinity(0))
print("Number of Cores available: ",num_cores)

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
    ABC_sum_5 (numpy array): Row sums of A.dot(B).multiply(C) (after setting A.dot(B).data[:]=1 if the entry was geq 5 and 0 otherwise) 
    AB_sum (numpy array): Row sums of A.dot(B) (after setting A.dot(B).data[:]=1) """

    AB=A[0:stepsize, :].dot(B)

    AB=coo_matrix(AB)
    #Create copy for ABC_sum_5
    AB_5=AB.copy()

    AB.data[:]=1
    AB_sum=np.array(AB.sum(axis=1)).flatten()

    AB=AB.multiply(C[0:stepsize, :])
    ABC_sum=np.array(AB.sum(axis=1)).flatten()

    mask=AB_5.data>=5
    AB_5.data[~mask]=0
    AB_5.data[mask]=1

    AB_5=AB_5.multiply(C[0:stepsize, :])
    ABC_sum_5=np.array(AB_5.sum(axis=1)).flatten()

    for k in range(stepsize, A.shape[0], stepsize):
        AB=A[k:k+stepsize, :].dot(B) #overwrite AB to save memory 
        AB_5=AB.copy()

        AB=coo_matrix(AB)
        AB.data[:]=1
        AB_sum=np.concatenate((AB_sum, np.array(AB.sum(axis=1)).flatten()))

        AB=AB.multiply(C[k:k+stepsize, :])
        ABC_sum=np.concatenate((ABC_sum, np.array(AB.sum(axis=1)).flatten()))   

        mask=AB_5.data>=5
        AB_5.data[~mask]=0
        AB_5.data[mask]=1
        AB_5=AB_5.multiply(C[k:k+stepsize, :])
        ABC_sum_5=np.concatenate((ABC_sum_5, np.array(AB_5.sum(axis=1)).flatten()))

    return ABC_sum, ABC_sum_5, AB_sum

def CD_t_memory_datetime(A, 
                         x, 
                         date, 
                         t, 
                         forward_citations_t, 
                         references, 
                         mean_references, 
                         stepsize=10000
                         ): 
    """ Calculate the CD_t=(N_F-N_B)/(N_F+N_B+N_R) index of papers released on a given date
    Note: Papers who make zero references but are cited at least once have a CD index of 1
    Papers who receive zero citations but make references that are cited at least once have a CD index of 0
    Args: 
    A (scipy sparse csr-matrix): Sparse adjacency matrix of citation graph
    x (numpy array): Node features which store the publication date of a given paper in datetime64 (D, M or Y format)
    date (np.datetime64): Calculate CD index for papers released in that date (D, M or Y format)
    t (int): Indicates until what year forward citations should be considered
    forward_citations_t (numpy array): Number of forward citations of papers within t years after publication
    references (numpy array): Number of references of papers 
    mean_references (numpy array): Mean number of references of papers published in the same field as the paper in the same year
    stepsize(int): parameter to execute a memory intensive matrix multiplication stepwise
    Returns: 
    indices_date (numpy array): Indices of papers published on date 
    CD (numpy array): CD_t index of papers published on date
    CD_simple (numpy array): Simplified CD_t index of papers published on date, also known as no k index
    di_nok_5 (numpy array): di_nok_5 index of papers published on date
    CD_paper_norm (numpy array): paper normalized CD index of papers published on date, replace N_R=max(N_R-references, 0) in the denominator
    CD_field_x_year_norm (numpy array): field x year normalized CD index of papers published on date, replace N_R=max(N_R-mean(references, field), 0) in the denominator
    mCD (numpy array): mCD_t index of papers published on date
    C (numpy array): C_t (consolidating dimension) index of papers published on date
    D (numpy array): D_t (disruptive dimension) index of papers published on date
    """
    
    #1st step: Calculate papers published in the years of interest
    #Papers published on date  
    indices_date=np.where(x == date)[0]

    #Extract the format of the date
    date_format=str(date.dtype)[-2]
    #Papers published between (date, date + t years]
    if date_format=='D':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(int(365.25*t),'D')))[0]
    elif date_format=='M':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(int(12*t),'M')))[0]
    elif date_format=='Y':
        indices_date_t=np.where((x > date) & (x <= date+np.timedelta64(t,'Y')))[0]
        print('Be aware of the sharp border for considering references and citations. Consider use of CD_t_memory instead.')
    else:
        return print('Date format not supported')


    #Papers published before date 
    indices_before_date=np.where(x < date)[0]

    #2nd step: Calculate N_F+N_B, i.e. the number of forward citations, and the number of references (to papers published before date)
    N_F_plus_N_B=forward_citations_t[indices_date]

    references=references[indices_date]
    mean_references=mean_references[indices_date]

    #3rd step: Calculate N_B and N_B+N_R  

    N_B, N_B_5, N_B_plus_N_R=dot_multiply_sum(A[indices_date, :][:, indices_before_date],
                                        A[indices_date_t, :][:, indices_before_date].transpose(),
                                        (csc_matrix(A[indices_date_t, :])[:,indices_date]).transpose(),
                                        stepsize=stepsize)

    #4th step: Calculate the various disruption indices of all papers published on date

    N_F=N_F_plus_N_B-N_B

    N_R=N_B_plus_N_R-N_B

    N_F_plus_N_B_plus_N_R=N_F+N_B_plus_N_R

    N_F_plus_N_B_5=N_F+N_B_5

    N_F_plus_N_B_plus_N_R_norm=N_F_plus_N_B+np.maximum(N_R-references, 0)

    N_F_plus_N_B_plus_N_R_mean_field=N_F_plus_N_B+np.maximum(N_R-mean_references, 0)
    
    CD=np.divide(
            N_F-N_B, 
            N_F_plus_N_B_plus_N_R,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R!=0  
            )
    
    CD_simple=np.divide(
            N_F-N_B, 
            N_F_plus_N_B,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B!=0 
            )
    
    di_nok_5=np.divide(
            N_F-N_B_5,
            N_F_plus_N_B_5,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_5!=0
            )
    
    CD_paper_norm=np.divide(
            N_F-N_B,
            N_F_plus_N_B_plus_N_R_norm,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R_norm!=0
            )
    
    CD_field_x_year_norm=np.divide(
            N_F-N_B,
            N_F_plus_N_B_plus_N_R_mean_field,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R_mean_field!=0
            )
    
    mCD=(N_F_plus_N_B)*CD

    C=np.divide(N_B,
            N_F_plus_N_B_plus_N_R,
            out=np.full_like(N_B, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R!=0  
            )
    
    D=np.divide(N_F,
            N_F_plus_N_B_plus_N_R,
            out=np.full_like(N_F, np.nan, dtype=float),
            where=N_F_plus_N_B_plus_N_R!=0 
            )

    return indices_date, CD, CD_simple, di_nok_5, CD_paper_norm,CD_field_x_year_norm, mCD, C, D, N_F, N_R, N_B,N_B_5

#Set up adjacency matrix for SciSciNet

#Load papers, publication date, rows and cols as numpy arrays

papers = np.load(DATA_PATH + "SciSciNet_node_list.npy")
x=np.load(DATA_PATH + "SciSciNet_publication_date_DAY.npy")
year=np.load(DATA_PATH + "SciSciNet_year.npy")
rows = np.load(DATA_PATH + "SciSciNet_adjacency_matrix_rows.npy")
cols = np.load(DATA_PATH + "SciSciNet_adjacency_matrix_cols.npy")
doctype=np.load(DATA_PATH + "SciSciNet_DocType.npy", allow_pickle=True)
fieldname=np.load(DATA_PATH + "SciSciNet_Field_Name.npy", allow_pickle=True)
subfieldname=np.load(DATA_PATH + "SciSciNet_Subfield_Name.npy", allow_pickle=True)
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
fieldname = fieldname[mask_journal]
subfieldname = subfieldname[mask_journal]
doctype = doctype[mask_journal]
#Delete rows, cols
del rows, cols 
gc.collect()

A=csr_matrix(A)
A=A[mask_journal, :][:,mask_journal]
A=coo_matrix(A)

#Set the forward citation window used for the calculation of the disruption indices 
t=5

#Calculate the references over the whole citation network
references=A.sum(axis=1)
references=np.array(references).flatten()

#Forward citations over whole citation network
forward_citations=A.sum(axis=0)
forward_citations=np.array(forward_citations).flatten()

# Calculate references made backwards in time, i.e. between (-infty, publication_date) (i.e. references made to papers published before the publication date)
mask=x[A.row]-x[A.col]<=np.timedelta64(0,'D')
A_hat=A.copy()
A_hat.data[mask]=0
references_before=A_hat.sum(axis=1)
references_before=np.array(references_before).flatten()

#Calculate the forward citations over the whole citation network between (publication date, publication date + t years] 
mask2=x[A.row]-x[A.col]>np.timedelta64(int(365.25*t),'D')

A_hat.data[mask2]=0
A_hat.eliminate_zeros()
forward_citations_5=A_hat.sum(axis=0)
forward_citations_5=np.array(forward_citations_5).flatten()

del mask, mask2, A_hat
gc.collect()

A = A.tocsr()
#Set up a dataframe to store the results 
SciSciNet_df=pd.DataFrame({
                        'paper_id': papers,
                        'publication_date': x,
                        'year': year,
                        'field_name': fieldname,
                        'subfield_name': subfieldname,
                        'references': references,
                        'references_before': references_before,
                        'forward_citations': forward_citations,
                        'forward_citations_5': forward_citations_5,
                        'cd_5':np.nan,
                        'di_nok': np.nan,
                        'di_nok_5': np.nan,
                        'cd_5_paper_norm': np.nan,
                        'cd_5_field_x_year_norm': np.nan,
                        'm_cd_5': np.nan,
                        'C': np.nan,
                        'D': np.nan,
                        'N_F': np.nan,
                        'N_R': np.nan,
                        'N_B': np.nan,
                        'N_B_5': np.nan,
                        })

#Compute the mean of all references per subfield and year
references_mean = SciSciNet_df.groupby(['year', 'subfield_name'])['references'].transform('mean').values

#Find out all unique publication dates between 1930 and 2017
mask=(x>=np.datetime64('1930-01-01')) & (x<=np.datetime64('2017-12-31'))
y=x[mask]
y=np.unique(y)
#Reverse order of y
y=y[::-1]

#Calculate the respective disruption indices for all papers published on a given date

result = Parallel(n_jobs = num_cores,verbose = 11)(delayed(CD_t_memory_datetime)(A, 
                                x, 
                                date, 
                                t, 
                                forward_citations_5, 
                                references,  # all references, as used for the paper normalization
                                references_mean,
                                stepsize=100000, 
                                ) for date in y) 
result = np.array(result,dtype = "object")

for k in range(len(result)):
    #Enter the results in the dataframe
    SciSciNet_df.loc[result[k][0],'cd_5']= result[k][1]#cd_5
    SciSciNet_df.loc[result[k][0],'di_nok']=result[k][2]#di_nok
    SciSciNet_df.loc[result[k][0],'di_nok_5']=result[k][3] #di_nok_5
    SciSciNet_df.loc[result[k][0],'cd_5_paper_norm']=result[k][4] #cd_5_paper_norm
    SciSciNet_df.loc[result[k][0], 'cd_5_field_x_year_norm']=result[k][5]
    SciSciNet_df.loc[result[k][0],'m_cd_5']=result[k][6] #m_cd_5
    SciSciNet_df.loc[result[k][0],'C']= result[k][7]#C
    SciSciNet_df.loc[result[k][0],'D']=result[k][8]#D
    SciSciNet_df.loc[result[k][0],'N_F']=result[k][9]#N_F
    SciSciNet_df.loc[result[k][0],'N_R']=result[k][10]#N_R
    SciSciNet_df.loc[result[k][0],'N_B']=result[k][11]#N_B
    SciSciNet_df.loc[result[k][0],'N_B_5']=result[k][12]#N_B_5

#Subset dataframe to only include papers published between 1930 and 2017
mask=(SciSciNet_df.publication_date>=np.datetime64('1930-01-01')) & (SciSciNet_df.publication_date<=np.datetime64('2017-12-31'))
SciSciNet_df=SciSciNet_df[mask]
SciSciNet_df.reset_index(drop=True, inplace=True)

#Save dataframe as csv
SciSciNet_df.to_csv(DATA_PATH + OUTPUT_FILE, index=False)