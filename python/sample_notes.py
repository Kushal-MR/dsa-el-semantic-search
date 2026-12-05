"""Create the demo corpus when the Notes directory is absent."""

from textwrap import wrap


_SAMPLES = (
    ("DSA/Stacks.pdf", (
        ("Stacks and browser history",
         "A stack is a last-in, first-out data structure. Web browsers use stacks to keep track "
         "of pages during navigation. When a user opens a new page, the browser pushes the current "
         "page onto the back history stack. Clicking Back pops the most recent page and restores it. "
         "The page being left moves onto a separate forward stack, so the Forward button can restore "
         "it again. A new navigation normally clears the forward stack. For example, after visiting "
         "Home, Library and Catalog in that order, Back returns to Library first, then Home. "
         "Push inserts an item at the top of the stack and pop removes that top item."),
        ("Undo with a stack",
         "A text editor can store each edit on an undo stack. When the user chooses Undo, the "
         "editor pops the latest command and applies its inverse. A second stack stores undone "
         "commands for Redo. Stack operations are also useful for matching parentheses and "
         "for storing return addresses while a program calls functions."),
    )),
    ("DSA/Searching.pdf", (
        ("Binary search",
         "Binary search finds a key in a sorted array by checking the middle element. "
         "If the key is smaller than the middle value, continue in the lower half. If it is larger, "
         "continue in the upper half. Each comparison halves the remaining interval, so the "
         "algorithm takes logarithmic time. With sixteen sorted entries, the search reaches "
         "a single candidate after at most four interval halvings."),
        ("Linear search",
         "Linear search examines items one by one until it finds the target or runs out of items. "
         "It works with unsorted lists and often fits tiny inputs. In the worst case it visits "
         "every element, so the number of comparisons grows in proportion to the list length."),
    )),
    ("Physics/Mechanics.pdf", (
        ("Conservation of mechanical energy",
         "When gravity and other conservative forces do the work, the total mechanical energy "
         "stays constant. As a ball falls, gravitational potential energy decreases and kinetic "
         "energy increases by the same amount. At the top of a swing the pendulum moves slowest. "
         "At the bottom it moves fastest. Friction can transfer some mechanical energy into heat."),
        ("Momentum and collisions",
         "Momentum equals mass times velocity. If outside forces give a system no net impulse, "
         "the total momentum before a collision equals the total momentum afterward. In an elastic "
         "collision, total kinetic energy is also conserved. In an inelastic collision, the objects "
         "may stick together and some kinetic energy becomes heat, sound, or deformation."),
        None,
    )),
)


def create_samples(notes):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen.canvas import Canvas

    notes.mkdir(parents=True)
    for name, pages in _SAMPLES:
        path = notes / name
        path.parent.mkdir(exist_ok=True)
        pdf = Canvas(str(path), pagesize=letter, invariant=1, pageCompression=1)
        for page in pages:
            if page:
                heading, body = page
                pdf.setFont("Helvetica-Bold", 22)
                pdf.drawString(58, 716, heading)
                lines = pdf.beginText(58, 674)
                lines.setFont("Helvetica", 12, leading=18)
                for line in wrap(body, width=77):
                    lines.textLine(line)
                pdf.drawText(lines)
            pdf.showPage()
        pdf.save()
