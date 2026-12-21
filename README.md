# Sspence
This is the code we hobbled together to dynamically phase electron crystallography data. It is not a fine-tuned production engine. 
Please point your Claude/Codex/Antigravity to implement your own version as you see fit. 

SSpence started as a homage to the late John Spence, who worked tirelessly on this for decades. Our original file was misspelled with two S's. We started to call it 'suspense' internally since that is what it looked like, and we decided to keep it. 

This code takes multiple integrated sweeps of electron crystallography data (done using dials or xds) and attempts to phase the data. 

It does this by first: applying what can be thought of as a de-extinction to the data - basically a dynamical correction that figures out scales and crystal thicknesses from random phases.

It then divides this out, and the remaining difference between the corrected data and the theoretical baseline are due to multi beam interference. We use only the triplet phase relationships here and anneal the phases.

The underlying assumption is that all the measured intensities, after correcting for dynamical effects, thickness, and orientation all have the same underlying atomic positions, or phases. 

This appears to work remarkably well. 
