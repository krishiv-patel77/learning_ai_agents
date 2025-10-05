import selenium.webdriver as webdriver
from selenium.webdriver.chrome.service import Service

# For the BrightData function
from selenium.webdriver import Remote, ChromeOptions
from selenium.webdriver.chromium.remote_connection import ChromiumRemoteConnection
from selenium.webdriver.common.by import By

# For parsing html content
from bs4 import BeautifulSoup

import time


# Make a function to get the html content of a given website
def manually_scrape_website(website):

    # Set your chrome driver path which is an external application that allows selenium to access chrome
    chrome_driver_path = "./chromedriver"

    # Select the options for your scraping like ignore images or ignore header or anything you want
    options = webdriver.ChromeOptions()

    # Initialize the web driver -> the service is provided by the chrome driver application you have
    driver = webdriver.Chrome(service=Service(chrome_driver_path), options=options)

    try:
        # Fetch the contents of the website
        driver.get(website)

        print("Page Loaded....")

        # Access the html content of the webpage
        html = driver.page_source

        # Sleep for a few seconds
        time.sleep(10)

        return html
    
    finally:
         # Shut down the driver
         driver.quit()


# BrightData function to override CAPTCHAs and other Blockers
def scrape_website(url):

    AUTH = 'brd-customer-hl_5b206b9c-zone-scraping_browser1:d5je6hq3p9ta'
    SBR_WEBDRIVER = f'https://{AUTH}@brd.superproxy.io:9515'

    print('Connecting to Browser API...')

    sbr_connection = ChromiumRemoteConnection(SBR_WEBDRIVER, 'goog', 'chrome')

    with Remote(sbr_connection, options=ChromeOptions()) as driver:
        print('Connected! Navigating...')
        driver.get(url)
        print('Taking page screenshot to file page.png')
        driver.get_screenshot_as_file('./page.png')
        print('Navigated! Scraping page content...')
        html = driver.page_source
        
        return html


# Now since we dont want to pass in all the html to the LLM, just the text, we need to clean the html
def extract_body_content(html_content):
     
     # Initialize the BeautifulSoup obj and specify that would would like to parse the html
     soup = BeautifulSoup(html_content, "html.parser")

     # Extract the body content
     body_content = soup.body

     if body_content:
         return str(body_content)
     else:
         return ""


# Extract only text from the DOM content
def clean_body_content(body_content):

    # Initialize the BeautifulSoup Object
    soup = BeautifulSoup(body_content, "html.parser")

    # Remove all script and style tags from the HTML
    # First access the tag
    for script_or_style in soup(['script', 'style']):

        # remove the tag
        script_or_style.extract()

    # This function get_text extracts all text from the DOM and ignores tags liek <div> and <p> and anything else
    # The separator is to separate text from different elements with a new line 
    # cleaned_content is a string where you would have like text from a div then \n and then text from some other element, \n and so on
    cleaned_content = soup.get_text(separator='\n')

    # Okay so not we are splitting all lines in cleaned content at every \n using splitlines method
    # Then for each of those lines, we check to see if its not white space, if it is then we ignore it and if not then:
    # Then we strip the leading and ending whitespace off of the line and join it with the original str
    # Finally the .join method which expects an iterable of strings joins those strings with "\n" in between them in this case but it could be anything
    cleaned_content = "\n".join(
        line.strip() for line in cleaned_content.splitlines() if (line.strip() != "")
    )

    return cleaned_content


# Now we want to split this DOM content into smaller chunks to feed into the LLM
def split_dom_content(dom_content, chunk_length=6000):

    # Iterate through dom_content with step size as the chunk length and then for each step
    # You will parse through the dom_content from starting step index to the end of step index

    return [
        dom_content[i: i + chunk_length] for i in range(0, len(dom_content), chunk_length)
    ]







