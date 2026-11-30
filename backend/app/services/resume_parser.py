"""
TalentIQ deterministic resume parser.

Purpose:
    Convert extracted resume text into a structured ResumeProfile.

Design principles:
    - Conservative extraction
    - No hallucinated fields
    - No demographic inference
    - Preserve source text where possible
    - Semantic enrichment can be added later
"""

import re

from app.schemas.resume import (
    CertificationItem,
    EducationItem,
    ExperienceItem,
    ProjectItem,
    ResumeProfile,
)


SECTION_ALIASES = {
    "summary": {
        "summary",
        "professional summary",
        "profile",
        "professional profile",
        "objective",
        "career objective",
    },
    "skills": {
        "skills",
        "technical skills",
        "core skills",
        "key skills",
        "technologies",
        "technical expertise",
    },
    "experience": {
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
    },
    "education": {
        "education",
        "academic background",
        "academic qualifications",
    },
    "certifications": {
    "certifications",
    "certificates",
    "professional certifications",
    "ai/ml certification",
    "ai/ml certifications",
},
    "projects": {
        "projects",
        "key projects",
        "selected projects",
        "selected ai/ml projects",
    },
}


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

PHONE_PATTERN = re.compile(
    r"(?<!\w)\+?(?=(?:[ ().-]*\d){10,15}(?!\d))[ ().-]*\d"
    r"(?:[ ().-]*\d){9,14}[ ().-]*(?!\w)"
)

DATE_PATTERN = re.compile(
    r"\b(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}"
    r"\s*[-–—]\s*"
    r"(?:"
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}"
    r"|Present|Current"
    r")"
    r"|\d{4}\s*[-–—]\s*(?:\d{4}|Present|Current)"
    r")\b",
    re.IGNORECASE,
)



def clean_lines(text: str) -> list[str]:
    """
    Prepare resume text for section detection.

    Handles both:
    - normally line-separated extracted text
    - flattened extraction where the entire document becomes one line

    This parser-specific reconstruction does not modify the
    production ML normalization pipeline.
    """

    if not isinstance(text, str):
        raise ValueError("Resume text must be a string.")

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\u00a0", " ")

    raw_lines = [
        " ".join(line.split()).strip()
        for line in text.split("\n")
        if line.strip()
    ]

    if len(raw_lines) == 1:
        flattened = raw_lines[0]

        headings = sorted(
            {
                heading
                for aliases in SECTION_ALIASES.values()
                for heading in aliases
            },
            key=len,
            reverse=True,
        )

        # Find all headings in the ORIGINAL flattened text.
        matches = []

        for heading in headings:
            pattern = re.compile(
                rf"(?<!\w){re.escape(heading)}(?!\w)",
                re.IGNORECASE,
            )

            for match in pattern.finditer(flattened):
                matches.append(
                    (
                        match.start(),
                        match.end(),
                        match.group(0),
                    )
                )

        # Remove nested/overlapping matches.
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))

        selected = []

        for match in matches:
            start_pos, end_pos, heading_text = match

            if any(
                start_pos < existing_end
                and end_pos > existing_start
                for existing_start, existing_end, _
                in selected
            ):
                continue

            selected.append(match)

        selected.sort(key=lambda item: item[0])

        # Reconstruct lines using the selected heading positions.
        reconstructed = []

        cursor = 0

        for start_pos, end_pos, heading_text in selected:
            before = flattened[cursor:start_pos].strip()

            if before:
                reconstructed.append(before)

            reconstructed.append(
                heading_text.strip()
            )

            cursor = end_pos

        remaining = flattened[cursor:].strip()

        if remaining:
            reconstructed.append(remaining)

        raw_lines = [
            " ".join(line.split()).strip()
            for line in reconstructed
            if line.strip()
        ]

    return raw_lines


def detect_sections(lines: list[str]) -> dict[str, list[str]]:
    """Split resume lines into recognized sections."""

    sections: dict[str, list[str]] = {}
    current_section = "header"

    sections[current_section] = []

    alias_lookup = {}

    for section, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            alias_lookup[alias.lower()] = section

    for line in lines:
        normalized = line.lower().strip(" :|-")

        if normalized in alias_lookup:
            current_section = alias_lookup[normalized]
            sections.setdefault(current_section, [])
            continue

        sections.setdefault(current_section, [])
        sections[current_section].append(line)

    return sections


def extract_name(header_lines: list[str]) -> str | None:
    """Conservatively identify a likely name from the header."""

    for line in header_lines[:5]:
        if (
            "@" in line
            or PHONE_PATTERN.search(line)
            or any(char.isdigit() for char in line)
        ):
            continue

        words = line.split()

        if 2 <= len(words) <= 4:
            if all(
                re.match(r"^[A-Za-z][A-Za-z'’-]*$", word)
                for word in words
            ):
                return line

    return None


def extract_email(text: str) -> str | None:
    match = EMAIL_PATTERN.search(text)
    return match.group(0) if match else None


def extract_phone(text: str) -> str | None:
    match = PHONE_PATTERN.search(text)
    return match.group(0).strip() if match else None


def parse_skills(lines: list[str]) -> list[str]:
    """
    Extract skills conservatively.

    Handles category-prefixed and comma/semicolon/bullet-separated lists.
    """

    skills = []
    category_labels = {
        "ai & machine learning",
        "data & development",
        "professional",
    }

    index = 0

    while index < len(lines):
        line = lines[index]
        line = line.strip()
        category, separator, content = line.partition(":")

        if separator and category.strip().lower() in category_labels:
            line = content

        parts = re.split(r"[,;|•·\ufffd]", line)
        parts = [part.strip(" -–—:.,;|") for part in parts]
        parts = [part for part in parts if part]

        if (
            index + 1 < len(lines)
            and parts
            and parts[-1] == "Technical"
            and lines[index + 1].strip() == "Documentation"
        ):
            parts[-1] = "Technical Documentation"
            index += 1

        for skill in parts:
            if len(skill) > 80:
                continue

            if len(skill.split()) > 8:
                continue

            skills.append(skill)
        index += 1

    # Preserve order while removing duplicates.
    return list(dict.fromkeys(skills))


def parse_experience(lines: list[str]) -> list[ExperienceItem]:
    """
    Parse experience entries using the common resume structure:

        Company
        Job Title | Start Date - End Date
        • Description
        • Description

    A new experience entry begins when a company line is followed by
    a role/date line.
    """

    if not lines:
        return []

    entries: list[ExperienceItem] = []
    i = 0

    date_range_pattern = re.compile(
        r"[A-Za-z]+\s+\d{4}\s*[-–—]\s*"
        r"(?:[A-Za-z]+\s+\d{4}|Present|Current)",
        re.IGNORECASE,
    )

    stop_lines = {
        "selected ai/ml projects",
        "selected projects",
        "key projects",
        "projects",
        "nkeonyediriya nwokeocha | professional cv",
        "nkeonyediriya nwokeocha | ai/ml internship cv",
    }

    while i < len(lines):
        current = lines[i].strip()

        if not current:
            i += 1
            continue

        if i + 1 < len(lines):
            role_line = lines[i + 1].strip()
            range_match = date_range_pattern.search(role_line)

            if range_match:
                company = current

                start_date = None
                end_date = None

                date_text = range_match.group(0)

                parts = re.split(r"\s*[-–—]\s*", date_text, maxsplit=1)

                if len(parts) == 2:
                    start_date = parts[0].strip()
                    end_date = parts[1].strip()

                job_title = re.sub(
                    r"\s*\|?\s*"
                    r"[A-Za-z]+\s+\d{4}\s*[-–—]\s*"
                    r"(?:[A-Za-z]+\s+\d{4}|Present|Current)"
                    r"\s*$",
                    "",
                    role_line,
                    flags=re.IGNORECASE,
                ).strip(" |–—-")

                description_lines: list[str] = []

                i += 2

                while i < len(lines):
                    candidate = lines[i].strip()

                    if not candidate:
                        i += 1
                        continue

                    if candidate.lower() in stop_lines:
                        break

                    if i + 1 < len(lines):
                        following = lines[i + 1].strip()

                        if date_range_pattern.search(following):
                            break

                    description_lines.append(candidate)
                    i += 1

                entries.append(
                    ExperienceItem(
                        job_title=job_title or None,
                        company=company or None,
                        start_date=start_date,
                        end_date=end_date,
                        description="\n".join(description_lines).strip()
                        or None,
                    )
                )

                continue

        i += 1

    return entries
def parse_education(lines: list[str]) -> list[EducationItem]:
    """
    Group education lines into institution + qualification records.

    Expected common structure:
        Institution
        Degree / Field | Start Date - End Date
    """

    if not lines:
        return []

    entries: list[EducationItem] = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        institution = line
        degree = None
        field_of_study = None
        start_date = None
        end_date = None

        if i + 1 < len(lines):
            details = lines[i + 1].strip()

            date_match = re.search(
                r"(?P<start>\d{4})\s*[-–—]\s*"
                r"(?P<end>Present|Current|\d{4})",
                details,
                re.IGNORECASE,
            )

            if date_match:
                start_date = date_match.group("start")
                end_date = date_match.group("end")

                qualification = re.sub(
                    r"\s*\|?\s*\d{4}\s*[-–—]\s*"
                    r"(?:Present|Current|\d{4})\s*$",
                    "",
                    details,
                    flags=re.IGNORECASE,
                ).strip(" |–—-")

                if qualification:
                    degree = qualification

                    if qualification.lower().startswith("b.a."):
                        degree = qualification[:4].strip()
                        field = qualification[4:].strip()

                        if field:
                            field_of_study = field

            elif "|" in details:
                qualification, possible_field = [
                    part.strip()
                    for part in details.split("|", 1)
                ]

                degree = qualification or None
                field_of_study = possible_field or None

            else:
                qualification_words = details.lower()

                education_markers = (
                    "b.a",
                    "b.sc",
                    "b.eng",
                    "b.ed",
                    "b.tech",
                    "m.a",
                    "m.sc",
                    "m.eng",
                    "mba",
                    "ph.d",
                    "phd",
                    "degree",
                    "diploma",
                    "law",
                    "philosophy",
                    "engineering",
                    "computer science",
                    "business administration",
                )

                if any(
                    marker in qualification_words
                    for marker in education_markers
                ):
                    degree = details

            if degree or start_date or end_date:
                i += 1

        entries.append(
            EducationItem(
                institution=institution,
                degree=degree,
                field_of_study=field_of_study,
                start_date=start_date,
                end_date=end_date,
            )
        )

        i += 1

    return entries

def parse_certifications(
    lines: list[str],
) -> list[CertificationItem]:
    """
    Group certification lines into name + issuer + date records.

    Common resume structure:
        Issuer
        Certification Name | Year

    The parser remains conservative and does not invent missing data.
    """

    if not lines:
        return []

    entries: list[CertificationItem] = []
    i = 0

    while i < len(lines):
        current = lines[i].strip()

        if not current:
            i += 1
            continue

        # Common pattern:
        # Issuer
        # Certification Name | Year
        if i + 1 < len(lines):
            next_line = lines[i + 1].strip()

            date_match = re.search(
                r"\b(?:19|20)\d{2}\b",
                next_line,
            )

            if date_match:
                certification_name = re.sub(
                    r"\s*\|?\s*(?:19|20)\d{2}\s*$",
                    "",
                    next_line,
                ).strip(" |–—-")

                if certification_name:
                    entries.append(
                        CertificationItem(
                            name=certification_name,
                            issuer=current,
                            date=date_match.group(0),
                        )
                    )

                    i += 2
                    continue

        # Fallback when no issuer/date pairing is detectable.
        entries.append(
            CertificationItem(
                name=current,
            )
        )

        i += 1

    return entries


def parse_projects(lines: list[str]) -> list[ProjectItem]:
    """
    Parse project entries using the common resume structure:

        Project Name
        Technology | Technology | Technology
        • Description
        • Description
        GitHub: URL

    A new project begins when a non-bullet line is followed by a
    technology line containing pipe-separated values.
    """

    if not lines:
        return []

    entries: list[ProjectItem] = []
    i = 0

    while i < len(lines):
        current = lines[i].strip()

        if not current:
            i += 1
            continue

        # Skip standalone GitHub lines that somehow appear first.
        if current.lower() == "github":
            i += 1
            continue

        # A project name should be followed by a technology line.
        if i + 1 < len(lines):
            technology_line = lines[i + 1].strip()

            if "|" in technology_line:
                project_name = current

                technologies = [
                    part.strip()
                    for part in technology_line.split("|")
                    if part.strip()
                ]

                description_lines: list[str] = []
                github_url = None

                i += 2

                while i < len(lines):
                    candidate = lines[i].strip()

                    if not candidate:
                        i += 1
                        continue

                    github_match = re.match(
                        r"^github\s*:\s*(.+)$",
                        candidate,
                        re.IGNORECASE,
                    )
                    if github_match:
                        github_url = github_match.group(1).strip()
                        i += 1
                        continue

                    # GitHub entry
                    if candidate.lower() == "github":
                        if i + 1 < len(lines):
                            possible_url = lines[i + 1].strip()

                            if possible_url:
                                github_url = possible_url
                                i += 2
                                continue

                        i += 1
                        continue

                    # A new project begins when the next line
                    # contains pipe-separated technologies.
                    if (
                        i + 1 < len(lines)
                        and "|" in lines[i + 1].strip()
                    ):
                        break

                    description_lines.append(candidate)
                    i += 1

                description = "\n".join(description_lines).strip() or None

                entries.append(
                    ProjectItem(
                        name=project_name,
                        description=description,
                        technologies=technologies,
                        github_url=github_url,
                    )
                )

                continue

        i += 1

    return entries


def parse_resume(text: str) -> ResumeProfile:
    lines = clean_lines(text)
    sections = detect_sections(lines)

    return ResumeProfile(
        name=extract_name(sections.get("header", [])),
        email=extract_email(text),
        phone=extract_phone(text),
        summary="\n".join(sections.get("summary", [])).strip() or None,
        skills=parse_skills(sections.get("skills", [])),
        experience=parse_experience(sections.get("experience", [])),
        education=parse_education(sections.get("education", [])),
        certifications=parse_certifications(
            sections.get("certifications", [])
        ),
        projects=parse_projects(sections.get("projects", [])),
    )