"""Text used to fill synthetic documents.

Everything here was written for this project. Names, companies, codes and phone
numbers are invented. Identifiers are deliberately invalid: GSTIN-like codes use
state code 00 (never issued) and phone numbers start with 1-5 (Indian mobile
numbers start with 6-9).
"""

from __future__ import annotations

ENGLISH_NOTICE_TITLES = [
    "Notice to Residents",
    "Library Membership Rules",
    "Water Supply Schedule",
    "Annual General Meeting",
    "Office Relocation Notice",
    "Exam Hall Instructions",
    "Community Health Camp",
    "Parking Guidelines",
]

ENGLISH_SENTENCES = [
    "All visitors must sign the register at the front desk before entering the building.",
    "The water supply will be interrupted on Tuesday from 9:30 AM to 1:00 PM.",
    "Please carry a printed copy of the application form and two passport size photographs.",
    "Members may borrow up to 4 books at a time for a period of 21 days.",
    "Late returns are charged at Rs. 2 per day for each item.",
    "The meeting will begin at 10:15 AM in Hall 3 on the second floor.",
    "Vehicles parked outside the marked area will be moved without further notice.",
    "Candidates should reach the centre at least 45 minutes before the reporting time.",
    "Calculators, mobile phones and smart watches are not allowed inside the hall.",
    "The camp offers free eye tests and blood pressure checks for people above 40 years.",
    "Queries can be sent to the help desk between 10 AM and 5 PM on working days.",
    "The new office is located opposite the bus stand, next to the post office.",
    "Residents are requested to separate dry waste and wet waste every morning.",
    "A minimum of 25 members must be present for the vote to be valid.",
    "The revised fee of Rs. 1,250 applies to all bookings made after 1 April 2026.",
    "Keep this letter safely, as a duplicate copy will not be issued.",
    "The committee approved a budget of Rs. 3,75,000 for repairs to the main gate.",
    "Children below 12 years must be accompanied by an adult at all times.",
    "Requests received after the closing date will be considered in the next quarter.",
    "Power backup is available only for lifts, corridors and the water pump.",
    "The training covers basic first aid, fire safety and emergency contacts.",
    "Please check your name, address and date of birth before signing the form.",
    "Refunds are processed within 7 to 10 working days to the original account.",
    "The gate on the north side will remain closed until the road work is complete.",
]

# (English, Hindi, Kannada). The same row carries the same meaning in each language.
PARALLEL_SENTENCES: list[tuple[str, str, str]] = [
    ("Please bring your identity card.", "कृपया अपना पहचान पत्र साथ लाएँ।", "ದಯವಿಟ್ಟು ನಿಮ್ಮ ಗುರುತಿನ ಚೀಟಿ ತನ್ನಿ."),
    ("The office is closed on Sunday.", "कार्यालय रविवार को बंद रहेगा।", "ಭಾನುವಾರ ಕಚೇರಿ ಮುಚ್ಚಿರುತ್ತದೆ."),
    ("Fill in the form and submit it.", "आवेदन पत्र भरकर जमा करें।", "ಅರ್ಜಿಯನ್ನು ಭರ್ತಿ ಮಾಡಿ ಸಲ್ಲಿಸಿ."),
    ("Water supply starts at 6 AM.", "पानी की आपूर्ति सुबह छह बजे से होगी।", "ನೀರು ಸರಬರಾಜು ಬೆಳಿಗ್ಗೆ ಆರು ಗಂಟೆಗೆ ಆರಂಭವಾಗುತ್ತದೆ."),
    ("Everyone must stand in the queue.", "सभी लोग कतार में खड़े रहें।", "ಎಲ್ಲರೂ ಸಾಲಿನಲ್ಲಿ ನಿಲ್ಲಬೇಕು."),
    ("Pay the electricity bill on time.", "बिजली का बिल समय पर जमा करें।", "ವಿದ್ಯುತ್ ಬಿಲ್ ಸಮಯಕ್ಕೆ ಪಾವತಿಸಿ."),
    ("Maintain silence in the library.", "पुस्तकालय में शांति बनाए रखें।", "ಗ್ರಂಥಾಲಯದಲ್ಲಿ ಮೌನವಾಗಿರಿ."),
    (
        "Contact the help desk for details.",
        "अधिक जानकारी के लिए सूचना केंद्र से संपर्क करें।",
        "ಹೆಚ್ಚಿನ ಮಾಹಿತಿಗಾಗಿ ಮಾಹಿತಿ ಕೇಂದ್ರವನ್ನು ಸಂಪರ್ಕಿಸಿ.",
    ),
    ("Park vehicles only in the marked area.", "वाहन केवल निर्धारित स्थान पर खड़े करें।", "ವಾಹನಗಳನ್ನು ನಿಗದಿತ ಸ್ಥಳದಲ್ಲಿ ನಿಲ್ಲಿಸಿ."),
    (
        "Exam results will be out next week.",
        "परीक्षा का परिणाम अगले सप्ताह घोषित होगा।",
        "ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ ಮುಂದಿನ ವಾರ ಪ್ರಕಟವಾಗಲಿದೆ.",
    ),
    ("Help us keep this place clean.", "स्वच्छता बनाए रखने में सहयोग करें।", "ಸ್ವಚ್ಛತೆ ಕಾಪಾಡಲು ಸಹಕರಿಸಿ."),
    ("The meeting starts at 3 PM.", "बैठक दोपहर तीन बजे शुरू होगी।", "ಸಭೆ ಮಧ್ಯಾಹ್ನ ಮೂರು ಗಂಟೆಗೆ ನಡೆಯಲಿದೆ."),
    ("New members can apply now.", "नए सदस्य पंजीकरण के लिए आवेदन कर सकते हैं।", "ಹೊಸ ಸದಸ್ಯರು ನೋಂದಣಿಗೆ ಅರ್ಜಿ ಸಲ್ಲಿಸಬಹುದು."),
    ("Keep medicines away from children.", "दवाइयाँ बच्चों की पहुँच से दूर रखें।", "ಔಷಧಿಗಳನ್ನು ಮಕ್ಕಳಿಂದ ದೂರವಿಡಿ."),
    ("The road is closed for repairs.", "मरम्मत कार्य के कारण मार्ग बंद है।", "ರಸ್ತೆ ದುರಸ್ತಿ ಕಾರಣ ಮಾರ್ಗ ಮುಚ್ಚಲಾಗಿದೆ."),
    ("Keep the fee receipt safely.", "शुल्क की रसीद संभालकर रखें।", "ಶುಲ್ಕದ ರಸೀದಿಯನ್ನು ಜೋಪಾನವಾಗಿಡಿ."),
]

PARALLEL_TITLES: list[tuple[str, str, str]] = [
    ("Public Notice", "सार्वजनिक सूचना", "ಸಾರ್ವಜನಿಕ ಪ್ರಕಟಣೆ"),
    ("Water Supply", "जल आपूर्ति", "ನೀರು ಸರಬರಾಜು"),
    ("Library", "पुस्तकालय", "ಗ್ರಂಥಾಲಯ"),
    ("Health Camp", "स्वास्थ्य शिविर", "ಆರೋಗ್ಯ ಶಿಬಿರ"),
    ("Important Information", "महत्वपूर्ण जानकारी", "ಮಹತ್ವದ ಮಾಹಿತಿ"),
]

# Labels that sit on the same line as an English label and a Latin-script value.
PARALLEL_LABELS: list[tuple[str, str, str]] = [
    ("Office Hours", "कार्यालय समय", "ಕಚೇರಿ ಸಮಯ"),
    ("Date", "दिनांक", "ದಿನಾಂಕ"),
    ("Place", "स्थान", "ಸ್ಥಳ"),
    ("Contact", "संपर्क", "ಸಂಪರ್ಕ"),
    ("Fee", "शुल्क", "ಶುಲ್ಕ"),
]

FIRST_NAMES = [
    "Aarav", "Bhavna", "Chetan", "Deepa", "Farhan", "Gita", "Harish", "Imran",
    "Jaya", "Kiran", "Lakshmi", "Manoj", "Nisha", "Omkar", "Priya", "Rahul",
    "Sana", "Tarun", "Usha", "Vikram",
]  # fmt: skip
LAST_NAMES = [
    "Acharya", "Bhat", "Desai", "Gowda", "Hegde", "Iyer", "Joshi", "Khan",
    "Kulkarni", "Menon", "Naik", "Patil", "Rao", "Sharma", "Shetty", "Verma",
]  # fmt: skip
CITIES = [
    ("Bengaluru", "560"), ("Mysuru", "570"), ("Hubballi", "580"), ("Mangaluru", "575"),
    ("Pune", "411"), ("Jaipur", "302"), ("Lucknow", "226"), ("Nagpur", "440"),
    ("Kochi", "682"), ("Indore", "452"),
]  # fmt: skip

COMPANY_FIRST = [
    "Nandi", "Kaveri", "Sahyadri", "Lotus", "Bluebell", "Malnad", "Deccan", "Silverline",
    "Greenleaf", "Sunrise", "Pinnacle", "Tungabhadra",
]  # fmt: skip
COMPANY_SECOND = [
    "Traders", "Electricals", "Stationers", "Hardware", "Enterprises", "Agro Supplies",
    "Textiles", "Office Solutions",
]  # fmt: skip
SHOP_SECOND = ["Super Mart", "Provision Store", "Bakery", "Fresh Mart", "Medicals", "Cafe"]

INVOICE_ITEMS = [
    "LED Bulb 9W", "Copper Wire 90m", "A4 Paper Ream", "Steel Bracket", "Office Chair",
    "Extension Board", "Ink Cartridge", "PVC Pipe 1 inch", "Cotton Fabric", "Wall Paint 4L",
    "Switch Panel", "File Folder", "Drill Bit Set", "Packing Tape", "Garden Hose",
]  # fmt: skip
RECEIPT_ITEMS = [
    "Rice 5kg", "Toor Dal 1kg", "Milk 500ml", "Bread", "Sunflower Oil", "Sugar 1kg",
    "Tea Powder", "Biscuits", "Bath Soap", "Coffee 200g", "Salt 1kg", "Curd 400g",
    "Tomato 1kg", "Onion 2kg", "Notebook",
]  # fmt: skip
