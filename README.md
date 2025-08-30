# How to get the images
1. Visit inaturalist.org/observations. Hit the filter button, and
in the bottom right, hit Download. Here is where you can choose filters
for species, geographic setting, etc... Here's the query parameters I
used in this dataset:
quality_grade=research&identifications=most_agree&iconic_taxa%5B%5D=Plantae&place_id=29&taxon_id=47602&photo_license=CC-BY&verifiable=true&spam=false
2. Once you're done with all your filters, de-select all columns besides
image_url. Then hit export which will download a csv file with each image
url on a new line.
3. Run build_dataset.py. This takes all the urls from the csv file and downloads
the images into their respective folder.
4. Make sure to install python dependencies (`pip install -r requirements.txt`)
5. Run the main function and play around with the parameters to see how it effects
training loss, validation loss, accuracy, etc...